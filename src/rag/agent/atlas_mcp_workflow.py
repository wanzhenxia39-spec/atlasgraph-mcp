"""Serial GraphRAG MCP host shared by interactive and single-question entry points."""

import argparse
import asyncio
import json
from pathlib import Path

from rag.common.context import Context
from rag.harness.checkpoint import Checkpoint, valid_id
from rag.harness.evidence import Evidence, EvidenceManager, RunResult, Verifier
from rag.harness.guard import REQUESTS
from rag.harness.router import RoutingError, ToolRouter
from rag.harness.runtime import Execution, RunTrace
from rag.harness.sandbox import run_host
from rag.harness.settings import HarnessSettings
from rag.mcp.client import MCPClient
from rag.model import AtlasLLM
from rag.prompt.mcp_prompt import MCPToolPrompt
from rag.prompt.split_query_prompt import PlanStep, SplitQueryPrompt
from rag.utils.config import rag_config as config
from rag.utils.log import rag_logger as log


class AtlasMCPWorkflow:
    def __init__(
        self,
        client: MCPClient,
        split_prompt: SplitQueryPrompt | None = None,
        map_prompt: MCPToolPrompt | None = None,
        context: Context | None = None,
        *,
        llm: AtlasLLM | None = None,
        settings: HarnessSettings | None = None,
        log_dir: Path | None = None,
    ):
        self.client = client
        self.context = context or Context()
        self.split_prompt = split_prompt or SplitQueryPrompt()
        self.map_prompt = map_prompt or MCPToolPrompt()
        self.llm = llm or AtlasLLM.from_config(chat=True)
        self.settings = settings or config.harness
        self.log_dir = log_dir or config.log_dir_path
        self._lock = asyncio.Lock()

    async def _plan(
        self, question: str, tools: list[dict], execution: Execution
    ) -> list[PlanStep]:
        prompt = self.split_prompt.build_prompt(
            available_tools=tools,
            query=question,
            history=self.context.get_messages()[-6:],
            max_steps=self.settings.max_steps,
        )
        response = await execution.complete("planning", prompt)
        try:
            steps = self.split_prompt.parse_response(response)
        except json.JSONDecodeError:
            # Preserve the original single-question fallback for unparseable model text.
            steps = [PlanStep(query=question)]
            execution.trace.record("plan_fallback")
        if len(steps) > self.settings.max_steps:
            raise ValueError("计划超出步骤上限")
        execution.trace.record(
            "planning", steps=len(steps), content=[s.model_dump() for s in steps]
        )
        return steps

    async def _step(
        self, router: ToolRouter, index: int, step: PlanStep, history: list
    ) -> list[Evidence]:
        trace = router.execution.trace
        previous = None
        while True:
            try:
                call = await router.route(index, step, history, previous)
            except RoutingError:
                if previous is None:
                    raise
                return []
            if call == previous:
                trace.record("duplicate_skipped", step=index)
                return []
            result = await router.execution.call(call, index)
            items = router.evidence.add(index, call, result)
            history.append(
                {
                    "step": index,
                    "query": step.query,
                    "tool": call.name,
                    "database": call.arguments["database"],
                    "arguments": {
                        k: v for k, v in call.arguments.items() if k != "schema"
                    },
                    "sample": [item.content for item in items[:3]],
                }
            )
            passed = Verifier.sufficient(items, trace.run_id, index)
            trace.record(
                "verification", step=index, passed=passed, evidence_count=len(items)
            )
            if passed:
                return items
            if call.name not in {"execute_cypher", "get_multi_hop_paths"}:
                return []
            if trace.metrics["replans"] >= self.settings.max_replans:
                return []
            previous = call
            trace.metrics["replans"] += 1
            trace.record("replan", step=index, reason="empty_evidence")

    async def _execute(
        self,
        question: str,
        execution: Execution,
        evidence: EvidenceManager,
        snapshot: Checkpoint,
        restore: bool,
    ) -> tuple[str, str]:
        async with asyncio.timeout(self.settings.tool_timeout_s):
            tools = [
                tool
                for tool in await self.client.list_tools()
                if tool["name"] in REQUESTS
            ]
        if not tools:
            raise ValueError("当前 MCP 会话没有可用的图查询工具")
        execution.trace.record("discovery", tools=[tool["name"] for tool in tools])
        router = ToolRouter(execution, tools, self.map_prompt, evidence)
        trace = execution.trace
        if snapshot.ttl:
            snapshot.bind(getattr(self.client, "endpoint", None), tools)
        if restore:
            state = snapshot.load()
            question = state["question"]
            plan = self.split_prompt.parse_response(json.dumps(state["plan"]))
            history = state["history"]
            completed = state["completed"]
            trace.metrics["replans"] = state["replans"]
            # Recovery must pass today's server-side access checks before reusing records.
            for database, saved in state["graphs"].items():
                await router.ensure_schema(database, completed + 1)
                live = evidence.graphs[database].graph_schema.model_dump()
                if live != saved:
                    raise ValueError("图库结构或可见范围已变化，请重新查询")
            evidence.items = [Evidence.model_validate(row) for row in state["items"]]
            trace.record("restored", completed=completed)
        else:
            plan = await self._plan(question, tools, execution)
            history = list(self.context.get_messages()[-6:])
            completed = 0

        def save(completed_steps):
            if snapshot.ttl:
                snapshot.save(
                    question=question,
                    plan=[step.model_dump() for step in plan],
                    history=history,
                    completed=completed_steps,
                    replans=trace.metrics["replans"],
                    graphs={
                        name: graph.graph_schema.model_dump()
                        for name, graph in evidence.graphs.items()
                    },
                    items=[item.model_dump() for item in evidence.items],
                )
                trace.record("checkpoint", completed=completed_steps)

        if not restore:
            save(0)
        dependencies = {dep for step in plan for dep in step.depends_on}
        for index, step in enumerate(plan[completed:], completed + 1):
            items = await self._step(router, index, step, history)
            if not items:
                return (
                    "insufficient",
                    f"步骤 {index} 未获得有效证据，无法据此回答问题。",
                )
            save(index)
        targets = [
            item
            for item in evidence.items
            if item.step not in dependencies
            or item.source_tool in {"execute_cypher", "get_multi_hop_paths"}
        ]

        prompt = Verifier.answer_prompt(question, targets)
        response = await execution.complete("synthesis", prompt)
        try:
            answer = Verifier.render(response, targets)
            execution.trace.record("citations", passed=True)
        except ValueError:
            execution.trace.record(
                "citations", passed=False, fallback="verified_records"
            )
            answer = Verifier.records(targets)
        # Remember the database and generated statements for follow-up questions.
        # Evidence is always collected again within the new run.
        activity = [
            {
                "tool": event["tool"],
                "database": event["database"],
                "cypher": event["sample"][0]["cypher"]
                if event["tool"] == "text2cypher"
                else None,
            }
            for event in history
            if "tool" in event
        ]
        self.context.add_message("user", content=question)
        self.context.add_message(
            "assistant", content={"answer": answer[:1500], "tools": activity}
        )
        del self.context.message_history[:-6]
        return "success", answer

    async def run(
        self,
        question: str = "",
        *,
        auto_connect: bool = False,
        resume: str | None = None,
    ) -> RunResult:
        """Start a fresh question or resume its last authenticated step snapshot."""
        async with self._lock:
            owns_session = auto_connect and self.client.session is None
            if resume is None and not question.strip():
                raise ValueError("请提供问题或恢复任务编号")
            if resume is not None and question:
                raise ValueError("恢复使用原任务问题，不能同时传入新问题")
            trace = RunTrace(question, self.settings, self.log_dir, resume)
            snapshot = Checkpoint(self.log_dir, trace.run_id, self.settings)
            evidence = EvidenceManager(trace.run_id, self.settings)
            execution = Execution(self.client, self.llm, self.settings, trace)
            status, answer = "cancelled", ""
            try:
                if owns_session:
                    await self.client.connect_to_server(
                        f"http://127.0.0.1:{config.mcp_port}/sse"
                    )
                with snapshot.lock():
                    async with asyncio.timeout(self.settings.sandbox.run_timeout_s):
                        status, answer = await self._execute(
                            question, execution, evidence, snapshot, resume is not None
                        )
                    snapshot.clear()
            except Exception as exc:  # noqa: BLE001 - keep the CLI usable after a failed run
                status = "failed"
                answer = f"查询失败（{type(exc).__name__}）{str(exc)[:500]}"
                trace.record("error", error=type(exc).__name__, content=answer)
            finally:
                trace.finish(status, answer, len(evidence.items))
                if owns_session:
                    await self.client.cleanup()
            return RunResult(
                run_id=trace.run_id,
                status=status,
                answer=answer,
                evidence=evidence.items,
                metrics=trace.metrics,
            )

    async def query(self, query: str) -> str:
        """Single-question API, including connection management for standalone use."""
        return (await self.run(query, auto_connect=True)).answer


async def _ask(
    endpoint: str, question: str | None, as_json: bool, resume: str | None
) -> None:
    history = []
    while True:
        try:
            query = (
                ""
                if resume
                else question or (await asyncio.to_thread(input, "\nQuery: ")).strip()
            )
        except EOFError:
            break
        if query.lower() == "quit":
            break
        if not query and not resume:
            continue
        try:
            reply = await run_host(endpoint, query, history, resume)
            result = RunResult.model_validate(reply["result"])
            history = reply["history"]
        except (ValueError, RuntimeError, OSError) as exc:
            if question or resume:
                raise SystemExit(str(exc)) from exc
            print(f"执行失败（{exc}）")
            continue
        print(result.model_dump_json() if as_json else result.answer)
        if result.status == "failed" and config.harness.sandbox.checkpoint_ttl_s:
            log.info("若已保存快照，可使用 --resume %s", result.run_id)
        if question or resume:
            if result.status == "failed":
                raise SystemExit(1)
            return


async def cli(*, demo: bool = False) -> None:
    parser = argparse.ArgumentParser(description="GraphRAG MCP Agent Harness")
    parser.add_argument("--rag_config", default="/root/rag/config/config.yaml")
    task_args = parser.add_mutually_exclusive_group()
    task_args.add_argument("--question", help="执行一次查询后退出")
    task_args.add_argument(
        "--resume", type=valid_id, help="从已验证步骤恢复指定 run_id"
    )
    parser.add_argument("--json", action="store_true", help="输出完整的证据和指标")
    if not demo:
        parser.add_argument("server_url")
    args = parser.parse_args()
    config.set_rag_server_path(args.rag_config, init_global_base=False)
    if not demo:
        await _ask(args.server_url, args.question, args.json, args.resume)
        return

    import uvicorn

    from rag.mcp.server import starlette_app

    server = uvicorn.Server(
        uvicorn.Config(
            starlette_app,
            host="127.0.0.1",
            port=config.mcp_port,
            access_log=False,
        )
    )
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(15):
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("本地 MCP 服务启动失败")
                await asyncio.sleep(0.05)
        question = (
            args.question
            or "获取project图库的schema，然后生成查询所有类型为Entity节点的cypher并执行"
        )
        await _ask(
            f"http://127.0.0.1:{config.mcp_port}/sse", question, args.json, args.resume
        )
    finally:
        server.should_exit = True
        await task
        log.info("本地 MCP 服务已关闭")


if __name__ == "__main__":
    asyncio.run(cli(demo=True))
