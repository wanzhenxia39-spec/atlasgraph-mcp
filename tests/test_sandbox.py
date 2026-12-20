import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.harness import sandbox
from rag.harness.network import authorize
from rag.harness.settings import HarnessSettings, SandboxSettings
from rag.mcp import atlas
from rag.utils.config import rag_config as config


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8001",
        "ftp://127.0.0.1:8000",
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:8000.evil",
        "http://127.0.0.1:8000/path?redirect=evil",
    ],
)
def test_network_policy_rejects_other_destinations(url):
    policy = SandboxSettings(allowed_endpoints={"127.0.0.1:8000"})
    assert authorize(policy, "http://127.0.0.1:8000/v1") == ("127.0.0.1", 8000)
    with pytest.raises((PermissionError, ValueError)):
        authorize(policy, url)


@pytest.mark.asyncio
async def test_blocked_target_and_payload_never_reach_driver(monkeypatch):
    settings = HarnessSettings(sandbox={"allowed_endpoints": [], "max_payload_mb": 1})
    monkeypatch.setattr(config, "harness", settings)
    with pytest.raises(PermissionError):
        await sandbox.run_tool("get_schema", {"database": "project"})
    with pytest.raises(ValueError, match="容量"):
        await sandbox.run_tool(
            "get_schema", {"database": "project", "value": "x" * 1024**2}
        )
    assert sandbox._active == 0


@pytest.mark.asyncio
async def test_process_limits_and_network_enforcement(monkeypatch, tmp_path):
    # Run the production worker bootstrap, replacing only a fixed tool implementation.
    worker = tmp_path / "probe.py"
    worker.write_text(f"""
import sys, os, socket, resource
sys.path.insert(0, {str(sandbox._WORKER.parents[2])!r})
from rag.harness.worker import main
from rag.mcp.tools import TOOLS
async def probe(database):
    try:
        socket.create_connection(("127.0.0.1", 9))
    except PermissionError:
        denied = True
    with open("local.txt", "w") as f:
        f.write("local")
    try:
        open({str(tmp_path / "outside.txt")!r}, "w")
    except PermissionError:
        file_denied = True
    return dict(file_denied=file_denied,pid=os.getpid(), cwd=os.getcwd(), secret=os.getenv("PARENT_SECRET"),
                denied=denied, cpu=resource.getrlimit(resource.RLIMIT_CPU)[0],
                memory=resource.getrlimit(resource.RLIMIT_AS)[0])
TOOLS["get_schema"] = probe
main()
""")
    monkeypatch.setenv("PARENT_SECRET", "private")
    monkeypatch.setattr(sandbox, "_WORKER", worker)
    monkeypatch.setattr(config, "harness", HarnessSettings(sandbox={"cpu_seconds": 8}))
    a, b = await asyncio.gather(
        *[sandbox.run_tool("get_schema", {"database": "project"}) for _ in range(2)]
    )
    assert a["pid"] != b["pid"] and a["cwd"] != b["cwd"]
    for result in (a, b):
        assert result["secret"] is None and result["denied"] and result["cpu"] == 8
        assert not Path(result["cwd"]).exists()
        assert result["file_denied"]
        if sys.platform == "linux":
            assert 0 < result["memory"] <= 1536 * 1024**2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_kills_group_and_releases_capacity(monkeypatch, tmp_path, cancel):
    worker = tmp_path / "hang.py"
    info = tmp_path / "info"
    worker.write_text(f"""
import json, os, signal, sys, time
sys.stdin.read()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open({str(info)!r}, "w") as stream:
    json.dump([os.getpid(), os.getcwd()], stream)
time.sleep(30)
""")
    settings = HarnessSettings(
        tool_timeout_s=1, sandbox={"cancel_grace_s": 0.1, "max_workers": 1}
    )
    monkeypatch.setattr(sandbox, "_WORKER", worker)
    monkeypatch.setattr(config, "harness", settings)
    pending = asyncio.create_task(
        sandbox.run_tool("get_schema", {"database": "project"})
    )
    async with asyncio.timeout(3):
        while not info.exists() or not info.stat().st_size:
            await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError, match="并发"):
            await sandbox.run_tool("get_schema", {"database": "project"})
        if cancel:
            pending.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await pending
    pid, directory = json.loads(info.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not Path(directory).exists() and sandbox._active == 0


def test_remote_kill_only_exact_unique_tag():
    stub = Mock()
    types = SimpleNamespace(
        PENDING=0, RUNNING=1, ListQueriesRequest=dict, KillQueryRequest=dict
    )
    query = "/*atlas-" + "a" * 32 + "*/ MATCH (n) RETURN n"
    current = SimpleNamespace(id=17, desc=query, state=1)
    untagged = SimpleNamespace(id=2, desc="MATCH (n) RETURN n", state=1)
    for queries in ([], [untagged], [current, current]):
        stub.ListQueries.return_value.queries = queries
        assert atlas.cancel_tagged_query(stub, types, b"t", query) == "no_unique_match"
    assert atlas.cancel_tagged_query(stub, types, b"t", untagged.desc) == "untagged"
    stub.KillQuery.assert_not_called()
    stub.ListQueries.return_value.queries = [untagged, current]
    stub.KillQuery.return_value.killed_query = current
    assert atlas.cancel_tagged_query(stub, types, b"t", query) == "kill_confirmed"
    stub.KillQuery.assert_called_once_with({"token": b"t", "query_id": 17})


@pytest.mark.asyncio
async def test_db_timeout_cancels_rpc(monkeypatch):
    session = atlas.QuerySession(None)
    rpc = Mock()
    session.active = (rpc, b"t", None)
    monkeypatch.setattr(config, "harness", HarnessSettings(db_timeout_s=0.01))
    with pytest.raises(TimeoutError, match="rpc_cancel_requested"):
        await atlas.db_call(time.sleep, 0.2, session=session)
    rpc.cancel.assert_called_once()


def test_snapshot_pruning_preserves_live_locks(tmp_path, monkeypatch):
    from rag.harness.checkpoint import Checkpoint

    settings = HarnessSettings(sandbox={"checkpoint_ttl_s": 60})
    a, b = [Checkpoint(tmp_path, key * 32, settings) for key in ("a", "b")]
    with a.lock():
        a.bind(None, [])
        a.save(question="test")
        now = time.time()
        monkeypatch.setattr("rag.harness.checkpoint.time.time", lambda: now + 120)
        with b.lock():
            assert a.path.exists()
        with pytest.raises(ValueError, match="正在运行"), a.lock():
            pass
    with b.lock():
        assert not a.path.exists()
