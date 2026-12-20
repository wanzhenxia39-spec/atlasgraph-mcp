from typing import Annotated, Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints
from referencing import Registry

from rag.harness.cypher import guard_cypher
from rag.harness.settings import HarnessSettings
from rag.schema.graph_schema import GraphSchema


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal["get_schema", "text2cypher", "execute_cypher", "get_multi_hop_paths"]
    arguments: dict[str, Any]


NonEmpty = Annotated[str, StringConstraints(min_length=1, max_length=512, pattern=r"\S")]


class DatabaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    database: NonEmpty


class GenerationRequest(DatabaseRequest):
    query: Annotated[str, StringConstraints(min_length=1, max_length=12000, pattern=r"\S")]
    schema_data: dict = Field(alias="schema")


class ExecutionRequest(DatabaseRequest):
    cypher: Annotated[str, StringConstraints(min_length=1, max_length=12000, pattern=r"\S")]


class TraversalRequest(DatabaseRequest):
    subjs_with_label: list[tuple[NonEmpty, NonEmpty]] = Field(min_length=1, max_length=20)
    depth: StrictInt = Field(default=4, ge=1, le=5)
    limit: StrictInt = Field(default=20, ge=1, le=100)

    def check_limits(self, limits: HarnessSettings) -> None:
        if self.depth > limits.max_depth or self.limit > limits.max_rows:
            raise ValueError(
                f"多跳查询超出限制，深度上限 {limits.max_depth}，行数上限 {limits.max_rows}"
            )

    def check_starts(self, graph: GraphSchema) -> None:
        sources = {src for src, edge, _ in graph.canonical_edge_labels if edge != "Extract"}
        for keyword, label in self.subjs_with_label:
            if any(ord(c) < 32 for c in keyword):
                raise ValueError("起点关键词含控制字符")
            if label not in graph.vertices:
                raise ValueError(f"未知或未授权的节点标签 {label}")
            if not any(p.property == "keyword" for p in graph.vertices[label].properties):
                raise ValueError(f"{label} 缺少 keyword 属性")
            if label not in sources:
                raise ValueError(f"{label} 没有可遍历的出边")

    def check_path(self, row: dict, graph: GraphSchema) -> None:
        labels, nodes, edges = row.get("labels"), row.get("nodes"), row.get("relations")
        if not all(isinstance(values, list) for values in (labels, nodes, edges)):
            raise ValueError("多跳结果缺少路径字段")
        if not (1 <= len(edges) <= self.depth and len(labels) == len(nodes) == len(edges) + 1):
            raise ValueError("路径长度不符合请求")
        if (nodes[0], labels[0]) not in self.subjs_with_label or "Extract" in edges:
            raise ValueError("路径起点或边类型不符合请求")
        for src, edge, dst in zip(labels[:-1], edges, labels[1:], strict=True):
            graph.validate_relation(src, edge, dst)


REQUESTS = {
    "get_schema": DatabaseRequest,
    "text2cypher": GenerationRequest,
    "execute_cypher": ExecutionRequest,
    "get_multi_hop_paths": TraversalRequest,
}


class ToolValidator:
    """Enforce local policy and the schemas advertised by this MCP session."""

    def __init__(self, tools: list[dict], limits: HarnessSettings):
        self.limits = limits
        self.schemas = {}
        for tool in tools:
            if tool["name"] in REQUESTS:
                schema = tool["input_schema"]
                Draft202012Validator.check_schema(schema)
                self.schemas[tool["name"]] = Draft202012Validator(schema, registry=Registry())

    def check_request(self, call: ToolCall) -> DatabaseRequest:
        if call.name not in self.schemas:
            raise ValueError("目标工具未在当前会话中注册")
        request = REQUESTS[call.name].model_validate(call.arguments)
        self.limits.check_database(request.database)
        if isinstance(request, TraversalRequest):
            request.check_limits(self.limits)
        return request

    def validate(self, call: ToolCall, graph: GraphSchema | None = None) -> None:
        request = self.check_request(call)
        if graph is not None:
            if isinstance(request, TraversalRequest):
                request.check_starts(graph)
            elif isinstance(request, ExecutionRequest):
                call.arguments["cypher"] = guard_cypher(request.cypher, graph, self.limits)
            elif isinstance(request, GenerationRequest):
                call.arguments["schema"] = graph.graph_schema.model_dump()
        error = next(self.schemas[call.name].iter_errors(call.arguments), None)
        if error:
            raise ValueError(
                f"MCP 参数 {error.json_path} 不符合 inputSchema 的 {error.validator} 约束"
            )
