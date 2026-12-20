from pydantic import ValidationError

from rag.harness.evidence import EvidenceManager
from rag.harness.guard import ToolCall, ToolValidator
from rag.harness.runtime import Execution
from rag.prompt.mcp_prompt import MCPToolPrompt
from rag.prompt.split_query_prompt import PlanStep

OUTPUTS = {
    "get_schema": "schema",
    "text2cypher": "cypher",
    "execute_cypher": "rows",
    "get_multi_hop_paths": "rows",
}


class RoutingError(ValueError):
    """No valid call after the configured generation attempts."""


class ToolRouter:
    def __init__(
        self,
        execution: Execution,
        tools: list[dict],
        prompt: MCPToolPrompt,
        evidence: EvidenceManager,
    ):
        self.execution = execution
        self.tools = tools
        self.validator = ToolValidator(tools, execution.settings)
        self.prompt = prompt
        self.evidence = evidence

    async def ensure_schema(self, database: str, step: int) -> None:
        if database in self.evidence.graphs:
            return
        lookup = ToolCall(name="get_schema", arguments={"database": database})
        self.validator.validate(lookup)
        self.execution.trace.record(
            "dependency", step=step, tool=lookup.name, content=lookup.arguments
        )
        self.evidence.save_schema(await self.execution.call(lookup, step))

    async def _prepare(
        self, call: ToolCall, step: PlanStep, index: int, previous: ToolCall | None
    ) -> None:
        args = call.arguments
        database = args.get("database")
        if not isinstance(database, str) or not database.strip():
            raise ValueError("缺少图库名 database")
        self.execution.settings.check_database(database)
        if step.expected != "auto" and OUTPUTS[call.name] != step.expected:
            raise ValueError(f"当前步骤需要 {step.expected} 类型的结果")
        if previous and (
            OUTPUTS[call.name] != "rows" or database != previous.arguments["database"]
        ):
            raise ValueError("补查必须在同一图库中获取数据")

        dependencies = self.evidence.dependencies(step.depends_on)
        if call.name == "text2cypher":
            if any(
                item.source_tool == "get_schema" and item.database != database
                for item in dependencies
            ):
                raise ValueError("生成步骤引用了其他图库的 Schema")
            args.setdefault("schema", {})
        elif call.name == "get_multi_hop_paths":
            args.setdefault("depth", min(4, self.execution.settings.max_depth))
            args.setdefault("limit", min(20, self.execution.settings.max_rows))
        elif call.name == "execute_cypher" and not previous:
            generated = [item for item in dependencies if item.source_tool == "text2cypher"]
            if generated:
                if len(generated) != 1 or generated[0].database != database:
                    raise ValueError("执行步骤必须对应同一图库中唯一的生成语句")
                args["cypher"] = generated[0].content["cypher"]

        # The host fills schema from the live dependency before inputSchema validation.
        if call.name == "text2cypher":
            self.validator.check_request(call)
        else:
            self.validator.validate(call)
        if call.name != "get_schema":
            await self.ensure_schema(database, index)
            self.validator.validate(call, self.evidence.graphs[database])

    async def route(
        self,
        index: int,
        step: PlanStep,
        history: list,
        previous: ToolCall | None = None,
    ) -> ToolCall:
        feedback = ""
        if previous:
            feedback = "上次未获得有效记录，请针对同一问题更换检索方式，禁止重复相同的调用。"
        for attempt in range(1, self.execution.settings.route_attempts + 1):
            prompt = self.prompt.build_prompt(
                available_tools=self.tools,
                query=step.query,
                expected=step.expected,
                depends_on=step.depends_on,
                history=history,
                feedback=feedback,
                max_depth=self.execution.settings.max_depth,
                max_rows=self.execution.settings.max_rows,
            )
            response = await self.execution.complete("routing", prompt)
            try:
                call = self.prompt.parse_response(response)
                await self._prepare(call, step, index, previous)
            except ValueError as exc:
                if isinstance(exc, ValidationError):
                    feedback = str(exc.errors(include_input=False, include_url=False))[:400]
                else:
                    feedback = str(exc)[:400]
                self.execution.trace.record(
                    "guard",
                    step=index,
                    attempt=attempt,
                    passed=False,
                    content=feedback,
                )
                continue
            self.execution.trace.record(
                "routing",
                step=index,
                attempt=attempt,
                tool=call.name,
                content=call.arguments,
            )
            return call
        raise RoutingError(f"工具参数校验失败，已停止调用。{feedback}")
