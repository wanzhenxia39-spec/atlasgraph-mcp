"""Read-only tool implementations executed inside the worker."""

from time import perf_counter
from typing import Any

from pydantic import StrictInt

from rag.harness.cypher import guard_cypher
from rag.harness.guard import GenerationRequest, TraversalRequest
from rag.mcp.atlas import db_call, live_schema, read_rows, traversal_query
from rag.schema.graph_schema import GraphSchema
from rag.utils.config import rag_config as config


async def get_schema(database: str) -> dict[str, Any]:
    """读取指定图库中允许访问的点、边、属性和关系方向。"""
    _, graph = await live_schema(database)
    return {"success": True, "database": database, **graph.graph_schema.model_dump()}


async def text2cypher(query: str, database: str, schema: dict) -> dict[str, Any]:
    """用当前图库 Schema 生成并校验只读 Cypher，返回 cypher 字段供执行工具使用。"""
    from rag.model import AtlasLLM
    from rag.prompt.fix_cypher_prompt import FixCypherPrompt
    from rag.prompt.question_transform_prompt import QuestionTransformPrompt
    from rag.prompt.text2cypher_prompt import Text2CypherPrompt
    from rag.prompt.text2schema_prompt import Text2SchemaPrompt

    GenerationRequest(query=query, database=database, schema=schema)
    if schema.get("database", database) != database:
        raise ValueError("Schema 来源与目标图库不一致")
    db, graph = await live_schema(database)
    graph.validate_subset(GraphSchema.from_json(schema))
    llm = AtlasLLM.from_config(chat=False)
    metrics = []

    async def generate(prompt, **values):
        start = perf_counter()
        response = await llm.acomplete_once(
            prompt.build_prompt(**values), config.harness.llm_timeout_s
        )
        metrics.append(
            {
                "stage": type(prompt).__name__,
                "model": llm.model,
                "duration_ms": round((perf_counter() - start) * 1000),
                **response.additional_kwargs,
            }
        )
        return prompt.parse_response(response)

    # The supplied schema is a hint. Only server-read metadata goes into generation.
    question = await generate(QuestionTransformPrompt(), input=query)
    try:
        selected = await generate(Text2SchemaPrompt(), input=question, schema=graph)
        graph.validate_subset(selected)
        current = graph.restrict(
            frozenset(selected.vertices), frozenset(selected.edges)
        )
    except ValueError:
        current = graph

    cypher = await generate(Text2CypherPrompt(), input=question, schema=current)
    errors = []
    for attempt in range(3):
        try:
            bounded = guard_cypher(cypher, graph, config.harness)
            await db_call(db.exec, f"EXPLAIN {bounded}", session=db)
            return {
                "success": True,
                "database": database,
                "cypher": bounded,
                "llm_calls": metrics,
                "repairs": attempt,
            }
        except (TimeoutError, ConnectionError):
            raise
        except Exception as exc:
            errors.append(str(exc)[:500])
            if attempt == 2:
                raise ValueError("Cypher 未通过三轮只读校验或 EXPLAIN") from exc
            cypher = await generate(
                FixCypherPrompt(),
                question=question,
                errors=errors,
                cypher=cypher,
                schema=graph,
            )


async def execute_cypher(database: str, cypher: str) -> dict[str, Any]:
    """在指定图库中执行一条只读 MATCH 查询，返回 query、columns、rows。"""
    db, graph = await live_schema(database)
    query = guard_cypher(cypher, graph, config.harness)
    return await read_rows(db, database, query, config.harness.max_rows)


async def get_multi_hop_paths(
    database: str,
    subjs_with_label: list[tuple[str, str]],
    depth: StrictInt | None = None,
    limit: StrictInt | None = None,
) -> dict[str, Any]:
    """查询起点的有向多跳路径。subjs_with_label 为 [[关键词, 节点标签]]，默认深度 4、最多 20 条。"""
    request = TraversalRequest(
        database=database,
        subjs_with_label=subjs_with_label,
        depth=min(4, config.harness.max_depth) if depth is None else depth,
        limit=min(20, config.harness.max_rows) if limit is None else limit,
    )
    request.check_limits(config.harness)
    db, graph = await live_schema(database)
    query = traversal_query(request, graph)
    result = await read_rows(db, database, query, request.limit)
    for row in result["rows"]:
        request.check_path(row, graph)
    return result


TOOLS = {
    fn.__name__: fn
    for fn in (get_schema, text2cypher, execute_cypher, get_multi_hop_paths)
}
