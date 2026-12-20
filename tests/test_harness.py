import asyncio
import json
from typing import ClassVar
from unittest.mock import AsyncMock

import pytest

from rag.agent.atlas_mcp_workflow import AtlasMCPWorkflow
from rag.harness.cypher import guard_cypher
from rag.harness.evidence import EvidenceManager
from rag.harness.guard import ToolCall, TraversalRequest
from rag.harness.settings import HarnessSettings
from rag.mcp import atlas, tools
from rag.prompt.split_query_prompt import SplitQueryPrompt
from rag.schema.graph_schema import GraphSchema
from rag.utils.config import rag_config as config

SCHEMA = {
    "vertices": [
        {"label": label, "properties": [{"property": "keyword", "type": "STRING"}]}
        for label in ["Person", "Company", "City"]
    ],
    "edges": [
        {
            "label": "In",
            "relations": [
                {"from_key": "Person", "to_key": "Company"},
                {"from_key": "Company", "to_key": "City"},
            ],
        },
    ],
}
GRAPH = GraphSchema.from_json(SCHEMA)
LIMITS = HarnessSettings(max_rows=10, max_depth=2)
QUERY = "MATCH (p:Person) RETURN p.keyword AS keyword"
READ = {"name": "execute_cypher", "arguments": {"database": "project", "cypher": QUERY}}
HOPS = {
    "name": "get_multi_hop_paths",
    "arguments": {
        "database": "project",
        "subjs_with_label": [["张三", "Person"]],
        "depth": 1,
        "limit": 1,
    },
}
PLAN = [{"query": "查询 project 的人员", "expected": "rows"}]


def test_schema_projection_and_reverse_path():
    assert len(GRAPH.edges) == len(GRAPH.graph_schema.edges) == 1
    assert len(GRAPH.canonical_edge_labels) == 2
    restricted = GRAPH.restrict(frozenset({"Person", "Company"}), None)
    assert restricted.canonical_edge_labels == {("Person", "In", "Company")}
    with pytest.raises(ValueError):
        restricted.validate_subset(GRAPH)
    query = 'MATCH (c:City)<-[:In]-(b:Company)<-[:In]-(a:Person) WHERE a.keyword = "DELETE" RETURN c.keyword;'
    assert guard_cypher(query, GRAPH, LIMITS).endswith("LIMIT 10")
    assert guard_cypher(QUERY + " LIMIT 2;", GRAPH, LIMITS) == QUERY + " LIMIT 2"


@pytest.mark.parametrize(
    "query",
    [
        QUERY + "; MATCH (n:Person) RETURN n",
        QUERY + " UNION MATCH (n:Person) RETURN n",
        QUERY + " LIMIT 11",
        "MATCH (p:Person) SET p.keyword = 'x' RETURN p",
        "MATCH (p:Person) DETACH DELETE p",
        "MATCH (p:Person) CALL db.labels() RETURN p",
        "MATCH (p:Person) RETURN unknown(p)",
        "MATCH (p:Person) RETURN p.secret",
        "MATCH (p:Person {missing: 1}) RETURN p",
        "MATCH (p:Hidden) RETURN p",
        "MATCH (p) RETURN p",
        "MATCH (p:Company)-[:In]->(c:Person) RETURN c",
        "MATCH (p:Person)-[:In]->(c:City) RETURN c",
        "MATCH (p:Person)-[:Other]->(c:Company) RETURN c",
        "MATCH (p:Person)-[:In*1..100]->(c:Company) RETURN c",
        "MATCH (p:Person)-[:In]->(c:Company)-[:In]->(s:City)<-[:In]-(t:Company) RETURN p",
    ],
)
def test_invalid_or_mutating_queries_are_rejected(query):
    with pytest.raises(ValueError):
        guard_cypher(query, GRAPH, LIMITS)


def test_multi_hop_checks_all_starts_and_escapes_literals():
    request = TraversalRequest(
        database="project", subjs_with_label=[('甲"乙', "Person")]
    )
    assert r"甲\"乙" in atlas.traversal_query(request, GRAPH)
    request.subjs_with_label.append(("乙", "City"))
    with pytest.raises(ValueError, match="出边"):
        atlas.traversal_query(request, GRAPH)
    with pytest.raises(ValueError, match="关系"):
        request.check_path(
            {
                "nodes": ['甲"乙', "乙"],
                "labels": ["Person", "City"],
                "relations": ["In"],
            },
            GRAPH,
        )


@pytest.mark.asyncio
async def test_server_denies_invalid_requests_and_propagates_db_failure(monkeypatch):
    def offline(name):
        raise ConnectionError("offline")

    monkeypatch.setattr(atlas, "open_database", offline)
    with pytest.raises(ValueError, match="图库"):
        await tools.get_schema("private")
    with pytest.raises(ValueError):
        await tools.get_multi_hop_paths("project", [("张三", "Person")], depth=6)
    with pytest.raises(ValueError):
        await tools.get_multi_hop_paths("project", [("张三", "Person")], limit=101)
    with pytest.raises(ConnectionError, match="offline"):
        await tools.get_schema("project")
    monkeypatch.setattr(config, "harness", HarnessSettings(db_timeout_s=0.005))
    import time

    with pytest.raises(TimeoutError):
        await atlas.db_call(time.sleep, 0.03)


def test_invalid_dependencies_and_mismatched_evidence():
    with pytest.raises(ValueError, match="依赖"):
        SplitQueryPrompt().parse_response('[{"query":"q","depends_on":[1]}]')
    manager = EvidenceManager("current", LIMITS)
    call = ToolCall.model_validate(READ)
    result = {
        "success": True,
        "database": "project",
        "query": QUERY,
        "rows": [{"name": "A"}],
        "columns": ["keyword"],
    }
    with pytest.raises(ValueError, match="字段"):
        manager.add(1, call, result)
    with pytest.raises(ValueError, match="来源"):
        manager.add(1, call, {**result, "database": "another"})
    with pytest.raises(ValueError, match="语句"):
        manager.add(1, call, {**result, "query": QUERY + " LIMIT 1"})
    assert not manager.items


@pytest.mark.asyncio
async def test_forged_graph_cannot_grant_server_access(monkeypatch):
    allowed = GRAPH.restrict(frozenset({"Company", "Person"}), None)
    db = AsyncMock()
    monkeypatch.setattr(tools, "live_schema", AsyncMock(return_value=(db, allowed)))
    with pytest.raises(ValueError, match="标签"):
        await tools.text2cypher("找城市", "project", SCHEMA)
    with pytest.raises(ValueError, match="标签"):
        await tools.execute_cypher("project", "MATCH (s:City) RETURN s")
    with pytest.raises(ValueError, match="出边"):
        await tools.get_multi_hop_paths("project", [("公司", "Company")])
    db.exec.assert_not_called()


class ScriptedModel:
    model = "fixture"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    async def acomplete_once(self, prompt, timeout):
        self.prompts.append(json.loads(prompt))
        return Response(json.dumps(next(self.responses), ensure_ascii=False))


class Response(str):
    additional_kwargs: ClassVar = {"token_counts": 3}


class Session:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    async def list_tools(self):
        return [
            {"name": name, "description": name, "input_schema": {"type": "object"}}
            for name in ("get_schema", "execute_cypher", "get_multi_hop_paths")
        ]

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        base = {"database": "project", "success": True}
        if name == "get_schema":
            return {**base, **SCHEMA}
        if name == "execute_cypher":
            return {
                **base,
                "query": arguments["cypher"],
                "columns": ["keyword"],
                "rows": self.rows,
            }
        row = {
            "nodes": ["张三", "公司"],
            "labels": ["Person", "Company"],
            "relations": ["In"],
        }
        return {**base, "query": "path", "columns": list(row), "rows": [row]}


@pytest.mark.asyncio
async def test_empty_rows_replan_then_reject_unknown_citation(tmp_path):
    session = Session([])
    model = ScriptedModel(
        [PLAN, READ, HOPS, [{"text": "编造", "evidence_ids": ["ev_999"]}]]
    )
    flow = AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path)
    result = await flow.run("查人员")
    assert result.status == "success", result.answer
    assert result.metrics["replans"] == 1
    assert session.calls == ["get_schema", "execute_cypher", "get_multi_hop_paths"]
    assert "编造" not in result.answer and "[ev_001]" in result.answer
    assert result.evidence[0].source_tool == "get_multi_hop_paths"
    assert "上次" in model.prompts[2]["feedback"]


@pytest.mark.asyncio
async def test_no_stale_evidence_or_duplicate_retry(tmp_path):
    session = Session([{"keyword": "A"}])
    model = ScriptedModel(
        [PLAN, READ, [{"text": "A", "evidence_ids": ["ev_001"]}], PLAN, READ, READ]
    )
    flow = AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path)
    first = await flow.run("查一次")
    session.rows = []
    second = await flow.run("再查一次")
    assert first.status == "success" and first.run_id != second.run_id
    assert second.status == "insufficient" and not second.evidence
    assert session.calls == ["get_schema", "execute_cypher"] * 2
    assert model.prompts[3]["history"]


@pytest.mark.asyncio
async def test_input_schema_and_model_validation_stop_before_execution(tmp_path):
    session = Session([])
    tools = await session.list_tools()
    tools[1]["input_schema"] = {
        "type": "object",
        "properties": {"cypher": {"maxLength": 8}},
    }
    session.list_tools = AsyncMock(return_value=tools)
    model = ScriptedModel([PLAN, {"name": "delete", "arguments": {}}, READ])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "failed" and "maxLength" in result.answer
    assert not session.calls
    assert len(model.prompts) == 3


@pytest.mark.asyncio
async def test_invalid_arguments_can_be_regenerated_and_timeout_is_bounded(tmp_path):
    session = Session([])
    original = session.call_tool

    async def timeout(name, arguments):
        if name == "execute_cypher":
            session.calls.append(name)
            await asyncio.sleep(1)
        return await original(name, arguments)

    session.call_tool = timeout
    model = ScriptedModel(
        [PLAN, {"name": "execute_cypher", "arguments": {"database": "other"}}, READ]
    )
    settings = HarnessSettings(tool_timeout_s=0.005, tool_retries=1, trace_content=True)
    flow = AtlasMCPWorkflow(session, llm=model, settings=settings, log_dir=tmp_path)
    result = await flow.run("查人员")
    assert result.status == "failed" and "TimeoutError" in result.answer
    assert result.metrics["retries"] == 1
    assert session.calls == ["get_schema", "execute_cypher", "execute_cypher"]
    assert "查人员" in (tmp_path / "harness" / f"{result.run_id}.json").read_text()


@pytest.mark.asyncio
async def test_standalone_query_always_releases_its_session(tmp_path):
    session = Session([])
    session.session = None
    session.connect_to_server = AsyncMock()
    session.cleanup = AsyncMock()
    session.list_tools = AsyncMock(side_effect=ConnectionError("offline"))
    flow = AtlasMCPWorkflow(session, llm=ScriptedModel([]), log_dir=tmp_path)
    assert "offline" in await flow.query("查图库")
    session.connect_to_server.assert_awaited_once()
    session.cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_schema_only_legacy_plan_and_rejected_execution(tmp_path):
    session = Session([])
    model = ScriptedModel(
        [
            ["读取 project 结构"],
            {"name": "get_schema", "arguments": {"database": "project"}},
            [{"text": "包含 Person", "evidence_ids": ["ev_001"]}],
            PLAN,
            READ,
            READ,
        ]
    )
    settings = HarnessSettings(allowed_vertices={"Company"})
    flow = AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path, settings=settings)
    result = await flow.run("读结构")
    assert result.status == "success"
    assert [v["label"] for v in result.evidence[0].content["vertices"]] == ["Company"]
    denied = await flow.run("查 Person")
    assert denied.status == "failed" and not denied.evidence
    assert session.calls == ["get_schema", "get_schema"]


@pytest.mark.asyncio
async def test_resume_completed_read_and_revalidate_schema(tmp_path):
    session = Session([{"keyword": "A"}])
    settings = HarnessSettings(sandbox={"checkpoint_ttl_s": 300})
    # The synthesizer runs out of replies after the database read completed.
    flow = AtlasMCPWorkflow(
        session, llm=ScriptedModel([PLAN, READ]), settings=settings, log_dir=tmp_path
    )
    interrupted = await flow.run("查人员")
    assert interrupted.status == "failed"
    run = interrupted.run_id
    save = tmp_path / "harness" / "checkpoints" / f"{run}.snapshot"
    assert save.is_file() and save.stat().st_mode & 0o077 == 0
    assert session.calls == ["get_schema", "execute_cypher"]
    new_session = Session([])
    final = ScriptedModel([[{"text": "A", "evidence_ids": ["ev_001"]}]])
    other = AtlasMCPWorkflow(
        new_session, llm=final, settings=settings, log_dir=tmp_path
    )
    resumed = await other.run(resume=run)
    assert resumed.status == "success", resumed.answer
    assert resumed.answer == "A [ev_001]" and resumed.run_id == run
    assert new_session.calls == ["get_schema"]
    assert not save.exists()
    assert (await other.run(resume=run)).status == "failed"
    assert len(list((tmp_path / "harness").glob(f"{run}*.json"))) == 3


@pytest.mark.asyncio
async def test_checkpoint_scope_integrity_expiry_and_access(monkeypatch, tmp_path):
    session = Session([{"keyword": "A"}])
    settings = HarnessSettings(sandbox={"checkpoint_ttl_s": 300})
    flow = AtlasMCPWorkflow(
        session, llm=ScriptedModel([PLAN, READ]), settings=settings, log_dir=tmp_path
    )
    run = (await flow.run("查人员")).run_id
    save = tmp_path / "harness" / "checkpoints" / f"{run}.snapshot"
    original = save.read_bytes()
    save.write_bytes(original + b"!")
    assert "完整性" in (await flow.run(resume=run)).answer
    save.write_bytes(original)
    session.endpoint = "http://different/sse"
    assert "策略" in (await flow.run(resume=run)).answer
    session.endpoint = None
    session.call_tool = AsyncMock(
        return_value={
            "database": "project",
            "success": True,
            "vertices": [],
            "edges": [],
        }
    )
    denied = await flow.run(resume=run)
    assert "可见范围" in denied.answer and not denied.evidence
    with pytest.raises(ValueError):
        await flow.run(resume="../not-a-run")
    import time

    now = time.time()
    monkeypatch.setattr("rag.harness.checkpoint.time.time", lambda: now + 301)
    assert "过期" in (await flow.run(resume=run)).answer
    assert not save.exists()


@pytest.mark.asyncio
async def test_workflow_deadline_cancels_discovery(tmp_path):
    session = Session([])
    session.list_tools = lambda: asyncio.sleep(5)
    settings = HarnessSettings(sandbox={"run_timeout_s": 0.02})
    flow = AtlasMCPWorkflow(
        session, llm=ScriptedModel([]), settings=settings, log_dir=tmp_path
    )
    result = await asyncio.wait_for(flow.run("超时"), 1)
    assert result.status == "failed" and "TimeoutError" in result.answer
