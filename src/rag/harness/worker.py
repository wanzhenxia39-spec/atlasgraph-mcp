"""Private subprocess entry point. Only the parent chooses the role and endpoints."""

import asyncio
import json
import os
import resource
import signal
import sys
import threading
import time
from pathlib import Path


def _limit(kind: int, value: int) -> None:
    _, hard = resource.getrlimit(kind)
    limit = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(kind, (limit, limit))


def _apply_limits(policy) -> None:
    _limit(resource.RLIMIT_CORE, 0)
    _limit(resource.RLIMIT_CPU, policy.cpu_seconds)
    _limit(resource.RLIMIT_FSIZE, policy.max_payload_mb * 1024**2)
    _limit(resource.RLIMIT_NOFILE, 256)
    memory = policy.memory_mb * 1024**2
    if sys.platform == "darwin":
        # macOS ru_maxrss uses bytes. RLIMIT_AS is not enforced here.
        def watch_rss():
            while resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= memory:
                time.sleep(0.05)
            os._exit(137)

        threading.Thread(target=watch_rss, daemon=True).start()
    else:
        _limit(resource.RLIMIT_AS, memory)


def _restrict_files(job):
    # This guard covers Python file operations. The deployment also mounts a
    # read-only root filesystem, independent of the interpreter.
    roots = [Path.cwd().resolve()]
    if job["role"] == "host":
        roots.append((Path(job["logs"]) / "harness").resolve())

    def check(event, args):
        if event == "open":
            path, _, flags = args
            if isinstance(path, int):
                return
            if not flags & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            ):
                if Path(os.fsdecode(path)).name in {
                    "config.yaml",
                    "config.local.yaml",
                    ".env",
                }:
                    raise PermissionError("工作进程不可读取服务配置文件")
                return
            paths = [path]
        elif event in {"os.remove", "os.mkdir", "os.rmdir", "os.chmod", "os.truncate"}:
            paths = args[:1]
        elif event == "os.rename":
            paths = args[:2]
        elif event in {"os.symlink", "os.link", "os.chdir"}:
            raise PermissionError("工作进程不可切换目录或创建链接")
        else:
            return
        for path in paths:
            if isinstance(path, int) or not any(
                Path(os.fsdecode(path)).resolve().is_relative_to(root) for root in roots
            ):
                raise PermissionError("沙箱禁止写入任务目录之外的路径")

    sys.addaudithook(check)


async def _execute(job, settings):
    from rag.harness.network import authorize, restrict_worker
    from rag.utils.config import rag_config as config

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    config.harness = settings
    for key, value in job["connection"].items():
        setattr(config, key, value)
    policy = settings.sandbox
    _restrict_files(job)
    if job["role"] == "tool":
        from rag.mcp.tools import TOOLS

        name = job["name"]
        targets = {authorize(policy, config.graph_url, http=False)}
        if name == "text2cypher":
            targets.add(authorize(policy, config.llm_url or config.llm_base))
        restrict_worker(targets)
        return await TOOLS[name](**job["arguments"])

    if job["role"] != "host":
        raise ValueError("未知沙箱角色")
    from rag.agent.atlas_mcp_workflow import AtlasMCPWorkflow
    from rag.mcp.client import MCPClient

    targets = {
        authorize(policy, job["endpoint"]),
        authorize(policy, config.chat_url or config.chat_base),
    }
    if settings.langfuse and os.environ.get("LANGFUSE_BASE_URL"):
        targets.add(authorize(policy, os.environ["LANGFUSE_BASE_URL"]))
    restrict_worker(targets)
    client = MCPClient()
    await client.connect_to_server(job["endpoint"])
    try:
        flow = AtlasMCPWorkflow(client, log_dir=Path(job["logs"]))
        flow.context.message_history = job["history"]
        result = await flow.run(job["question"], resume=job["resume"])
        return {
            "result": result.model_dump(mode="json"),
            "history": flow.context.get_messages(),
        }
    finally:
        await client.cleanup()


def main():
    os.umask(0o077)
    # Keep stdout exclusively for one JSON frame, even if the driver prints.
    output = os.fdopen(os.dup(1), "wb")
    with open(os.devnull, "wb") as null:
        os.dup2(null.fileno(), 1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rag.harness.settings import HarnessSettings

    request = json.load(sys.stdin.buffer)
    settings = HarnessSettings.model_validate(request["settings"])
    _apply_limits(settings.sandbox)
    try:
        result = asyncio.run(_execute(request["job"], settings))
        message = json.dumps({"result": result}, ensure_ascii=False).encode()
        if len(message) > settings.sandbox.max_payload_mb * 1024**2:
            raise ValueError("沙箱输出超过容量限制")
    except Exception as exc:  # noqa: BLE001 - sanitize worker failures at the IPC boundary
        # Do not echo driver errors, config or secrets over MCP.
        public = isinstance(
            exc, (ValueError, PermissionError, TimeoutError, ModuleNotFoundError)
        )
        kind = "ValueError" if isinstance(exc, ValueError) else type(exc).__name__
        message = json.dumps(
            {
                "error": kind,
                "message": str(exc)[:500] if public else type(exc).__name__,
            }
        ).encode()
    output.write(message + b"\n")
    output.close()


if __name__ == "__main__":
    main()
