"""AtlasGraph access shared by the four MCP tools."""

import asyncio
import json
import math
import re
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any
from uuid import uuid4

from rag.harness.guard import TraversalRequest
from rag.harness.network import authorize
from rag.schema.graph_schema import (
    EdgeModel,
    GraphSchema,
    GraphSchemaModel,
    PropertyModel,
    RelationModel,
    VertexModel,
)
from rag.utils.config import rag_config as config


class QuerySession:
    """One worker, one graph, one in-flight unary RPC. No process-wide query IDs."""

    def __init__(self, db):
        self.db = db
        self.lock = threading.Lock()
        self.cancelled = False
        self.active = None

    def exec(self, cypher: str):
        from driver3.grpc_build.graph_query_pb2 import ExecRequest
        from driver3.model.CypherResponse import CypherResponse

        # Only the worker may add a tag, after the read-only grammar check.
        tagged = config.harness.sandbox.tagged_query_cancel and not cypher.startswith(
            "SHOW "
        )
        statement = f"/*atlas-{uuid4().hex}*/ {cypher}" if tagged else cypher
        token = self.db.token()
        with self.lock:
            if self.cancelled:
                raise TimeoutError("查询已取消")
            rpc = self.db.graph_query_stub.Exec.future(
                ExecRequest(token=token, statement=statement)
            )
            self.active = (rpc, token, statement if tagged else None)
        try:
            response = CypherResponse.build_from_json(rpc.result().result)
            if response.errors:
                raise RuntimeError(response.errors)
            return response
        finally:
            with self.lock:
                self.active = None

    def cancel(self) -> str:
        with self.lock:
            self.cancelled = True
            active = self.active
        if active is None:
            return "no_active_rpc"
        rpc, token, statement = active
        rpc.cancel()
        if statement is None:
            return "rpc_cancel_requested"
        from driver3.grpc_build import graph_system_pb2 as messages

        return cancel_tagged_query(self.db.graph_sys_stub, messages, token, statement)


def cancel_tagged_query(stub, messages, token, statement: str) -> str:
    """Never kill by query text alone, by a partial match, or by 'latest query'."""
    if not re.match(r"^/\*atlas-[0-9a-f]{32}\*/ ", statement):
        return "untagged"
    queries = stub.ListQueries(messages.ListQueriesRequest(token=token)).queries
    matches = [
        q
        for q in queries
        if q.desc.strip() == statement.strip()
        and q.state in (messages.PENDING, messages.RUNNING)
    ]
    if len(matches) != 1:
        return "no_unique_match"
    qid = matches[0].id
    result = stub.KillQuery(messages.KillQueryRequest(token=token, query_id=qid))
    if (
        result.killed_query.id == qid
        and result.killed_query.desc.strip() == statement.strip()
    ):
        return "kill_confirmed"
    return "kill_unconfirmed"


def open_database(database: str) -> QuerySession:
    authorize(config.harness.sandbox, config.graph_url, http=False)
    from driver3.service.AtlasGraph import AtlasGraph
    from driver3.service.ConnectionConfiguration import ConnectionConfiguration

    # Leave a short window for explicit cancellation before the SDK's RPC deadline.
    conn = ConnectionConfiguration(
        config.graph_url,
        config.username,
        config.password,
        timeout=math.ceil(config.harness.db_timeout_s) + 1,
    )
    return QuerySession(AtlasGraph(conn).use(database))


async def _thread(operation: Callable, *args: Any) -> Any:
    # A wedged native call must not keep the disposable interpreter alive at shutdown.
    result = Future()

    def run():
        if result.set_running_or_notify_cancel():
            try:
                result.set_result(operation(*args))
            except BaseException as exc:  # noqa: BLE001 - relay thread errors to the waiter
                result.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return await asyncio.wrap_future(result)


async def db_call(operation: Callable, *args: Any, session=None) -> Any:
    try:
        async with asyncio.timeout(config.harness.db_timeout_s):
            return await _thread(operation, *args)
    except (TimeoutError, asyncio.CancelledError) as exc:
        status = "connect_timeout"
        if isinstance(session, QuerySession):
            try:
                async with asyncio.timeout(config.harness.sandbox.cancel_grace_s * 0.8):
                    status = await _thread(session.cancel)
            except Exception:  # noqa: BLE001 - preserve the original timeout or cancellation
                status = "cancel_unconfirmed"
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise TimeoutError(f"AtlasGraph 请求超时 ({status})") from exc


def _table(db: Any, query: str) -> tuple[list[str], list[dict]]:
    result = db.exec(cypher=query).result_set
    columns = result["header"]
    if len(columns) != len(set(columns)):
        raise ValueError("结果列名重复，请为投影设置不同的别名")
    return columns, [dict(zip(columns, row, strict=True)) for row in result["table"]]


def _groups(db: Any, statement: str) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for row in _table(db, statement)[1]:
        groups[row["LABEL_NAME"]].append(row)
    return groups


def _properties(rows: list[dict]) -> list[PropertyModel]:
    fields = {
        row["PROPERTY_NAME"]: row["TYPE"] for row in rows if row.get("PROPERTY_NAME")
    }
    return [PropertyModel(property=field, type=kind) for field, kind in fields.items()]


def _read_schema(db: Any) -> GraphSchema:
    vertices = [
        VertexModel(label=label, properties=_properties(rows))
        for label, rows in _groups(db, "SHOW VERTEX;").items()
    ]
    edges = []
    for label, rows in _groups(db, "SHOW EDGE;").items():
        pairs = set()
        for row in rows:
            relations = row["RELATIONS"]
            if isinstance(relations, str):
                relations = [relations]
            for relation in relations:
                parts = relation.split()
                if (
                    len(parts) != 4
                    or parts[0].upper() != "FROM"
                    or parts[2].upper() != "TO"
                ):
                    raise ValueError(f"无法读取边 {label} 的起止类型")
                pairs.add((parts[1], parts[3]))
        edges.append(
            EdgeModel(
                label=label,
                properties=_properties(rows),
                relations=[
                    RelationModel(from_key=src, to_key=dst)
                    for src, dst in sorted(pairs)
                ],
            )
        )
    schema = GraphSchema(GraphSchemaModel(vertices=vertices, edges=edges))
    return schema.restrict(
        config.harness.allowed_vertices, config.harness.allowed_edges
    )


async def live_schema(database: str) -> tuple[Any, GraphSchema]:
    config.harness.check_database(database)
    db = await db_call(open_database, database)
    return db, await db_call(_read_schema, db, session=db)


async def read_rows(db: Any, database: str, query: str, limit: int) -> dict:
    columns, rows = await db_call(_table, db, query, session=db)
    return {
        "success": True,
        "database": database,
        "query": query,
        "columns": columns,
        "rows": rows[:limit],
    }


def traversal_query(request: TraversalRequest, graph: GraphSchema) -> str:
    """Only validated integers and JSON-escaped literals enter this fixed template."""
    request.check_starts(graph)
    starts = " OR ".join(
        f"(label(s) = {json.dumps(label, ensure_ascii=False)} AND s.keyword = {json.dumps(keyword, ensure_ascii=False)})"
        for keyword, label in request.subjs_with_label
    )
    labels = json.dumps(sorted(graph.vertices), ensure_ascii=False)
    edges = json.dumps(sorted(graph.edges.keys() - {"Extract"}), ensure_ascii=False)
    return (
        f"MATCH p=(s)-[*1..{request.depth}]->(t) WHERE ({starts}) "
        f"AND all(n IN nodes(p) WHERE label(n) IN {labels}) "
        f"AND all(r IN relationships(p) WHERE type(r) IN {edges}) "
        "RETURN [n IN nodes(p) | label(n)] AS labels, "
        "[n IN nodes(p) | n.keyword] AS nodes, "
        "[r IN relationships(p) | type(r)] AS relations, "
        "[r IN relationships(p) | r.keyword] AS keywords "
        f"LIMIT {request.limit}"
    )
