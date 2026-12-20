"""A new interpreter, working directory and process group per question or tool."""

import asyncio
import json
import os
import signal
import sys
import tempfile
from pathlib import Path

import anyio

from rag.harness.settings import HarnessSettings
from rag.utils.config import rag_config as config
from rag.utils.log import rag_logger as log

_WORKER = Path(__file__).with_name("worker.py").resolve()


async def _stop(proc: asyncio.subprocess.Process, grace: float) -> None:
    # MCP notifications cancel the surrounding AnyIO scope. Reaping must still run.
    async def reap():
        # Drain the pipe if cancellation interrupted delivery of a large result.
        while await proc.stdout.read(65536):
            pass
        await proc.wait()

    with anyio.CancelScope(shield=True):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            await asyncio.wait_for(reap(), grace)
        except ProcessLookupError:
            pass
        except TimeoutError:
            log.warning("sandbox pid=%s cleanup deadline exceeded", proc.pid)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await reap()


async def launch(job: dict, settings: HarnessSettings, timeout: float) -> dict:
    policy = settings.sandbox
    limit = policy.max_payload_mb * 1024**2
    payload = json.dumps(
        {"job": job, "settings": settings.model_dump(mode="json")}, ensure_ascii=False
    ).encode()
    if len(payload) > limit:
        raise ValueError("沙箱输入超过容量限制")
    if os.name != "posix":
        raise RuntimeError("进程沙箱需要 Linux 或 macOS")
    with tempfile.TemporaryDirectory(prefix="atlas-") as work:
        env = {
            "PATH": os.defpath,
            "HOME": work,
            "TMPDIR": work,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if job["role"] == "host" and settings.langfuse:
            for name in (
                "LANGFUSE_PUBLIC_KEY",
                "LANGFUSE_SECRET_KEY",
                "LANGFUSE_BASE_URL",
            ):
                if name in os.environ:
                    env[name] = os.environ[name]
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            str(_WORKER),
            cwd=work,
            env=env,
            start_new_session=True,
            limit=limit,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(timeout):
                proc.stdin.write(payload)
                await proc.stdin.drain()
                proc.stdin.close()
                line = await proc.stdout.readline()
                await proc.wait()
        except TimeoutError as exc:
            raise TimeoutError("沙箱任务超过执行时限") from exc
        finally:
            if proc.returncode is None:
                await _stop(proc, policy.cancel_grace_s)
        if proc.returncode or not line:
            raise RuntimeError(f"沙箱进程异常退出或资源超限 (exit={proc.returncode})")
        response = json.loads(line)
        if "error" in response:
            kind = response["error"]
            if kind == "TimeoutError":
                log.warning("sandbox pid=%s %s", proc.pid, response["message"])
            cls = {
                "TimeoutError": TimeoutError,
                "ValueError": ValueError,
                "PermissionError": PermissionError,
                "ConnectionError": ConnectionError,
            }
            raise cls.get(kind, RuntimeError)(response["message"])
        return response["result"]


# The server event loop owns admission. Reject overload instead of queuing unbounded jobs.
_active = 0


async def run_tool(name: str, arguments: dict) -> dict:
    global _active
    settings = config.harness
    settings.check_database(arguments["database"])
    if _active >= settings.sandbox.max_workers:
        raise RuntimeError("沙箱并发已满，请稍后重试")
    connection = {k: getattr(config, k) for k in ("graph_url", "username", "password")}
    if name == "text2cypher":
        connection.update(
            {
                k: getattr(config, k)
                for k in ("llm_base", "llm_url", "llm_key", "llm_model", "llm_config")
            }
        )
    _active += 1
    try:
        return await launch(
            {
                "role": "tool",
                "name": name,
                "arguments": arguments,
                "connection": connection,
            },
            settings,
            settings.tool_timeout_s,
        )
    finally:
        _active -= 1


async def run_host(
    endpoint: str, question: str, history: list, resume: str | None
) -> dict:
    connection = {
        k: getattr(config, k)
        for k in ("chat_base", "chat_url", "chat_key", "chat_model", "llm_config")
    }
    policy = config.harness.sandbox
    return await launch(
        {
            "role": "host",
            "endpoint": endpoint,
            "question": question,
            "history": history,
            "resume": resume,
            "connection": connection,
            "logs": str(config.log_dir_path.resolve()),
        },
        config.harness,
        policy.run_timeout_s + policy.cancel_grace_s,
    )
