"""Real FastMCP, SSE, host and HTTP model client with local scripted backends."""

import asyncio
import json
import socket
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, HTTPException

from rag.harness import sandbox
from rag.harness.evidence import RunResult
from rag.harness.settings import HarnessSettings
from rag.mcp.client import MCPClient
from rag.mcp.server import starlette_app
from rag.utils.config import rag_config as config


def use_graph_worker(tmp_path, monkeypatch):
    # Inject the fixture into a new interpreter. Keep production IPC and all limits.
    queries = tmp_path / "queries"
    queries.touch()
    script = tmp_path / "test_worker.py"
    root = Path(__file__).resolve().parent
    script.write_text(
        f"""import sys
sys.path[:0] = [{str(root.parent / "src")!r}, {str(root)!r}]
from fake_graph import Graph
from rag.mcp import atlas
from rag.harness.worker import main
output = open({str(queries)!r}, "a")
atlas.open_database = lambda name: Graph(output)
main()
"""
    )
    monkeypatch.setattr(sandbox, "_WORKER", script)
    return queries


@pytest.mark.asyncio
async def test_serial_workflow_over_sse(monkeypatch, tmp_path):
    queries = use_graph_worker(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "harness", HarnessSettings(allowed_vertices={"Entity"}))
    model_requests = []
    plan = [
        {"query": "取 project 结构", "expected": "schema"},
        {"query": "查 Entity", "expected": "cypher", "depends_on": [1]},
        {"query": "执行语句", "expected": "rows", "depends_on": [2]},
    ]
    answers = iter(
        [
            plan,
            {"name": "get_schema", "arguments": {"database": "project"}},
            {
                "name": "text2cypher",
                "arguments": {"database": "project", "query": "查 Entity"},
            },
            "查找所有 Entity",
            {"vertices": [{"label": "Entity"}], "edges": []},
            "MATCH (n:Entity) RETURN n.keyword AS badAlias",
            "MATCH (n:Entity) RETURN n.keyword AS keyword",
            {"name": "execute_cypher", "arguments": {"database": "project"}},
            [{"text": "查到甲", "evidence_ids": ["ev_003"]}],
        ]
    )
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def complete(payload: dict):
        model_requests.append(payload)
        value = next(answers)
        if value is None:
            raise HTTPException(status_code=503)
        content = (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"total_tokens": 5, "completion_tokens": 2, "prompt_tokens": 3},
        }

    app.mount("/", starlette_app)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base = f"http://127.0.0.1:{sock.getsockname()[1]}"
    for prefix in ("llm", "chat"):
        monkeypatch.setattr(config, f"{prefix}_base", f"{base}/v1")
        monkeypatch.setattr(config, f"{prefix}_model", prefix)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    client = MCPClient()
    try:
        async with asyncio.timeout(10):
            while not server.started:
                await asyncio.sleep(0.01)
        await client.connect_to_server(f"{base}/sse")
        tools = await client.list_tools()
        assert {t["name"] for t in tools} == {
            "get_schema",
            "text2cypher",
            "execute_cypher",
            "get_multi_hop_paths",
        }
        monkeypatch.setattr(config, "log_dir_path", tmp_path)
        reply = await sandbox.run_host(
            f"{base}/sse", "查 project 的所有 Entity", [], None
        )
        result = RunResult.model_validate(reply["result"])
        assert reply["history"][0]["content"] == "查 project 的所有 Entity"
        assert result.status == "success", result.answer
        assert result.answer == "查到甲 [ev_003]"
        assert result.evidence[-1].content == {"keyword": "甲"}
        assert result.metrics["tokens"] == 45
        assert result.metrics["tool_calls"] == 3
        assert [request["model"] for request in model_requests] == ["chat"] * 3 + [
            "llm"
        ] * 4 + ["chat"] * 2
        assert "Hidden" not in json.dumps(model_requests, ensure_ascii=False)
        executed = [
            q for q in queries.read_text().splitlines() if not q.startswith("SHOW")
        ]
        assert executed == [
            "EXPLAIN MATCH (n:Entity) RETURN n.keyword AS badAlias LIMIT 100",
            "EXPLAIN MATCH (n:Entity) RETURN n.keyword AS keyword LIMIT 100",
            "MATCH (n:Entity) RETURN n.keyword AS keyword LIMIT 100",
        ]
        trace = (tmp_path / "harness" / f"{result.run_id}.json").read_text()
        assert "查到甲" not in trace
        assert json.loads(trace)["metrics"]["llm_calls"] == 9
        paths = await client.call_tool(
            "get_multi_hop_paths",
            {
                "database": "project",
                "subjs_with_label": [["甲", "Entity"]],
                "limit": 1,
            },
        )
        assert paths["rows"][0]["nodes"] == ["甲", "乙"]
        assert queries.read_text().splitlines()[-1].endswith("LIMIT 1")
        with pytest.raises(RuntimeError, match="调用失败"):
            await client.call_tool(
                "execute_cypher",
                {"database": "project", "cypher": "MATCH (n:Entity) DELETE n"},
            )
        assert not any("DELETE" in query for query in queries.read_text().splitlines())
        # Simulate a model outage after a completed read and restart the Host.
        monkeypatch.setattr(
            config,
            "harness",
            HarnessSettings(
                allowed_vertices={"Entity"}, sandbox={"checkpoint_ttl_s": 300}
            ),
        )
        answers = iter(
            [
                [{"query": "查 Entity", "expected": "rows"}],
                {
                    "name": "execute_cypher",
                    "arguments": {
                        "database": "project",
                        "cypher": "MATCH (n:Entity) RETURN n.keyword AS keyword",
                    },
                },
                None,
                [{"text": "查到甲", "evidence_ids": ["ev_001"]}],
            ]
        )
        failed = (await sandbox.run_host(f"{base}/sse", "查询", [], None))["result"]
        assert failed["status"] == "failed", failed
        before = len(queries.read_text().splitlines())
        resumed = (await sandbox.run_host(f"{base}/sse", "", [], failed["run_id"]))[
            "result"
        ]
        assert resumed["status"] == "success", resumed
        assert resumed["answer"] == "查到甲 [ev_001]"
        assert queries.read_text().splitlines()[before:] == [
            "SHOW VERTEX;",
            "SHOW EDGE;",
        ]

        # Cancellation must be forwarded over the wire, not just abandon the waiter.
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def hang(name, args):
            started.set()
            try:
                await asyncio.sleep(15)
            finally:
                cancelled.set()

        monkeypatch.setattr("rag.mcp.server.run_tool", hang)
        pending = asyncio.create_task(
            client.call_tool("get_schema", {"database": "project"})
        )
        await asyncio.wait_for(started.wait(), 2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(cancelled.wait(), 2)
    finally:
        try:
            await client.cleanup()
        finally:
            server.should_exit = True
            await task
            sock.close()
    assert client.session is None
