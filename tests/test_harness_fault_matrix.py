"""Inject model and tool failures into the real workflow and verify its outcomes."""

import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from test_harness import (
    GRAPH,
    HOPS,
    PLAN,
    QUERY,
    READ,
    SCHEMA,
    Response,
    ScriptedModel,
    Session,
)

from rag.agent.atlas_mcp_workflow import AtlasMCPWorkflow
from rag.harness.settings import HarnessSettings
from rag.mcp import tools
from rag.model import AtlasLLM
from rag.utils.config import rag_config as config

ANSWER = [{"text": "查到甲", "evidence_ids": ["ev_001"]}]


def query_call(cypher=QUERY, database="project"):
    return {
        "name": "execute_cypher",
        "arguments": {"database": database, "cypher": cypher},
    }


ROUTING_ERRORS = [
    pytest.param({"name": "delete", "arguments": {}}, id="unknown-tool"),
    pytest.param(
        {"name": "get_schema", "arguments": {"database": "project"}},
        id="wrong-output-type",
    ),
    pytest.param({"name": "execute_cypher", "arguments": {}}, id="missing-database"),
    pytest.param(query_call(database=None), id="null-database"),
    pytest.param(query_call(database="private"), id="unapproved-database"),
    pytest.param(
        {"name": "execute_cypher", "arguments": {"database": "project"}},
        id="missing-cypher",
    ),
    pytest.param(query_call(12), id="wrong-cypher-type"),
    pytest.param(
        {
            "name": "execute_cypher",
            "arguments": {**READ["arguments"], "extra": "invalid"},
        },
        id="unexpected-argument",
    ),
    pytest.param(query_call("MATCH (p:Hidden) RETURN p"), id="unknown-label"),
    pytest.param(query_call("MATCH (p:Person) RETURN p.secret"), id="unknown-property"),
    pytest.param(
        query_call("MATCH (c:Company)-[:In]->(p:Person) RETURN p"), id="wrong-direction"
    ),
    pytest.param(query_call("MATCH (p:Person) DELETE p"), id="mutation"),
    pytest.param(query_call(QUERY + " LIMIT 101"), id="oversized-limit"),
]


def events(tmp_path, run_id):
    return json.loads((tmp_path / "harness" / f"{run_id}.json").read_text())["events"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_call", ROUTING_ERRORS)
async def test_routing_regeneration_recovers(bad_call, tmp_path):
    session = Session([{"keyword": "甲"}])
    model = ScriptedModel([PLAN, bad_call, READ, ANSWER])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "success", result.answer
    assert result.answer == "查到甲 [ev_001]"
    assert session.calls == ["get_schema", "execute_cypher"]
    assert model.prompts[2]["feedback"]
    assert any(
        event["stage"] == "guard" and event["passed"] is False
        for event in events(tmp_path, result.run_id)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_call", ROUTING_ERRORS)
async def test_persistent_routing_failure_stops_at_budget(bad_call, tmp_path):
    session = Session([{"keyword": "甲"}])
    model = ScriptedModel([PLAN, bad_call, bad_call])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "failed" and not result.evidence
    assert "execute_cypher" not in session.calls
    assert len(model.prompts) == 3
    assert (
        sum(event["stage"] == "guard" for event in events(tmp_path, result.run_id)) == 2
    )


TRANSIENT_FAULTS = [
    pytest.param(ConnectionError, id="connection-error"),
    pytest.param(TimeoutError, id="explicit-timeout"),
    pytest.param(httpx.ConnectError, id="http-connect-error"),
    pytest.param(httpx.ReadTimeout, id="http-read-timeout"),
    pytest.param(None, id="elapsed-tool-deadline"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", TRANSIENT_FAULTS)
@pytest.mark.parametrize("persistent", [False, True], ids=["transient", "persistent"])
async def test_transport_fault_retries_are_bounded(fault, persistent, tmp_path):
    session = Session([{"keyword": "甲"}])
    original = session.call_tool
    attempts = 0

    async def inject(name, arguments):
        nonlocal attempts
        if name == "execute_cypher":
            attempts += 1
            if attempts == 1 or persistent:
                session.calls.append(name)
                if fault is None:
                    await asyncio.sleep(1)
                else:
                    raise fault("injected fault")
        return await original(name, arguments)

    session.call_tool = inject
    model = ScriptedModel([PLAN, READ, ANSWER])
    limits = HarnessSettings(tool_timeout_s=0.03, tool_retries=1)
    result = await AtlasMCPWorkflow(
        session, llm=model, settings=limits, log_dir=tmp_path
    ).run("查人员")
    assert result.metrics["retries"] == 1 and attempts == 2
    assert session.calls == ["get_schema", "execute_cypher", "execute_cypher"]
    if persistent:
        assert result.status == "failed" and not result.evidence
        assert len(model.prompts) == 2
    else:
        assert result.status == "success" and result.answer == "查到甲 [ev_001]"


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [ValueError, PermissionError, RuntimeError])
async def test_nontransient_tool_errors_are_not_retried(fault, tmp_path):
    session = Session([{"keyword": "甲"}])
    original = session.call_tool

    async def inject(name, arguments):
        if name == "execute_cypher":
            session.calls.append(name)
            raise fault("injected permanent error")
        return await original(name, arguments)

    session.call_tool = inject
    model = ScriptedModel([PLAN, READ])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "failed" and result.metrics["retries"] == 0
    assert session.calls == ["get_schema", "execute_cypher"]


BAD_RESULTS = [
    pytest.param({"database": "private"}, id="wrong-source"),
    pytest.param({"success": False}, id="failed-tool"),
    pytest.param({"query": "MATCH (p:Person) RETURN p"}, id="mismatched-query"),
    pytest.param({"query": ""}, id="missing-query"),
    pytest.param({"columns": []}, id="empty-columns"),
    pytest.param({"columns": ["keyword", "keyword"]}, id="duplicate-columns"),
    pytest.param({"columns": [42]}, id="nonstring-columns"),
    pytest.param({"rows": "invalid"}, id="nonlist-rows"),
    pytest.param({"rows": [["甲"]]}, id="wrong-row-type"),
    pytest.param({"rows": [{"other": "甲"}]}, id="wrong-row-fields"),
    pytest.param(
        {"rows": [{"keyword": str(i)} for i in range(101)]}, id="too-many-rows"
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("override", BAD_RESULTS)
async def test_bad_tool_results_cannot_become_evidence(override, tmp_path):
    session = Session([{"keyword": "甲"}])
    original = session.call_tool

    async def inject(name, arguments):
        result = await original(name, arguments)
        if name == "execute_cypher":
            result.update(override)
        return result

    session.call_tool = inject
    model = ScriptedModel([PLAN, READ])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "failed" and not result.evidence
    assert len(model.prompts) == 2
    assert result.metrics["retries"] == 0


BAD_ANSWERS = [
    pytest.param([{"text": "编造", "evidence_ids": ["ev_999"]}], id="unknown-id"),
    pytest.param([{"text": "编造", "evidence_ids": []}], id="missing-id"),
    pytest.param(
        [{"text": "编造 [ev_999]", "evidence_ids": ["ev_001"]}], id="id-in-text"
    ),
    pytest.param([{"text": "", "evidence_ids": ["ev_001"]}], id="empty-claim"),
    pytest.param([{"text": "编造", "evidence_ids": "ev_001"}], id="wrong-type"),
    pytest.param({"text": "编造", "evidence_ids": ["ev_001"]}, id="wrong-structure"),
    pytest.param([], id="empty-answer"),
    pytest.param(
        [{"text": "编造", "evidence_ids": ["ev_001"], "source": "unknown"}],
        id="unexpected-field",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", BAD_ANSWERS)
async def test_invalid_citations_fall_back_to_verified_records(answer, tmp_path):
    session = Session([{"keyword": "甲"}])
    model = ScriptedModel([PLAN, READ, answer])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run("查人员")
    assert result.status == "success" and result.answer == '[ev_001] {"keyword": "甲"}'
    assert any(
        event["stage"] == "citations" and event["passed"] is False
        for event in events(tmp_path, result.run_id)
    )


@pytest.mark.asyncio
async def test_missing_result_step_citation_falls_back(tmp_path):
    plan = [*PLAN, {"query": "查询其他人员", "expected": "rows"}]
    session = Session([{"keyword": "甲"}])
    model = ScriptedModel([plan, READ, READ, ANSWER])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run(
        "查两组人员"
    )
    assert result.status == "success"
    assert result.answer.splitlines() == [
        '[ev_001] {"keyword": "甲"}',
        '[ev_002] {"keyword": "甲"}',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,expected",
    [
        ("alternative-found", "success"),
        ("alternative-empty", "insufficient"),
        ("duplicate-call", "insufficient"),
        ("budget-exhausted", "insufficient"),
        ("different-database", "insufficient"),
    ],
)
async def test_empty_results_replan_within_scope(mode, expected, tmp_path):
    session = Session([])
    original = session.call_tool

    async def inject(name, arguments):
        result = await original(name, arguments)
        if mode == "alternative-empty" and name == "get_multi_hop_paths":
            result["rows"] = []
        return result

    session.call_tool = inject
    responses = [PLAN, READ]
    if mode == "different-database":
        responses.extend([query_call(database="private")] * 2)
    elif mode == "duplicate-call":
        responses.append(READ)
    elif mode != "budget-exhausted":
        responses.append(HOPS)
    if expected == "success":
        responses.append(ANSWER)
    limits = HarnessSettings(max_replans=0 if mode == "budget-exhausted" else 1)
    result = await AtlasMCPWorkflow(
        session,
        llm=ScriptedModel(responses),
        settings=limits,
        log_dir=tmp_path,
    ).run("查人员")
    assert result.status == expected, result.answer
    assert bool(result.evidence) == (expected == "success")
    assert result.metrics["replans"] == limits.max_replans
    assert session.calls.count("execute_cypher") == 1
    assert session.calls.count("get_multi_hop_paths") == int(
        mode.startswith("alternative")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"nodes": ["李四", "公司"]}, id="wrong-origin"),
        pytest.param({"labels": ["Person", "City"]}, id="wrong-target-label"),
        pytest.param({"relations": ["Extract"]}, id="excluded-edge"),
        pytest.param({"relations": ["Unknown"]}, id="unknown-edge"),
        pytest.param({"nodes": ["张三", "公司", "城市"]}, id="wrong-node-count"),
        pytest.param({"relations": []}, id="empty-path"),
        pytest.param({"relations": "In"}, id="wrong-path-type"),
    ],
)
async def test_malformed_paths_are_rejected(override, tmp_path):
    session = Session([])
    original = session.call_tool

    async def inject(name, arguments):
        result = await original(name, arguments)
        if name == "get_multi_hop_paths":
            result["rows"][0].update(override)
        return result

    session.call_tool = inject
    model = ScriptedModel([PLAN, HOPS])
    result = await AtlasMCPWorkflow(session, llm=model, log_dir=tmp_path).run(
        "查询关联路径"
    )
    assert result.status == "failed" and not result.evidence
    assert session.calls == ["get_schema", "get_multi_hop_paths"]
    assert len(model.prompts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "completed",
    [0, 1, 2, 3],
    ids=["after-plan", "after-first", "after-second", "before-answer"],
)
async def test_checkpoint_recovery_does_not_repeat_completed_queries(
    completed, tmp_path
):
    calls = [
        query_call(f"MATCH (p:Person) WHERE p.keyword = '{i}' RETURN p.keyword")
        for i in range(3)
    ]
    plan = [{"query": f"查询人员 {i}", "expected": "rows"} for i in range(3)]
    claims = [{"text": "查到甲", "evidence_ids": [f"ev_{i:03d}"]} for i in range(1, 4)]
    limits = HarnessSettings(sandbox={"checkpoint_ttl_s": 300})
    first = Session([{"keyword": "甲"}])
    flow = AtlasMCPWorkflow(
        first,
        llm=ScriptedModel([plan, *calls[:completed]]),
        settings=limits,
        log_dir=tmp_path,
    )
    interrupted = await flow.run("查三组人员")
    assert interrupted.status == "failed"
    assert first.calls.count("execute_cypher") == completed

    second = Session([{"keyword": "甲"}])
    recovered = await AtlasMCPWorkflow(
        second,
        llm=ScriptedModel([*calls[completed:], claims]),
        settings=limits,
        log_dir=tmp_path,
    ).run(resume=interrupted.run_id)
    assert recovered.status == "success", recovered.answer
    assert recovered.run_id == interrupted.run_id and len(recovered.evidence) == 3
    assert second.calls.count("execute_cypher") == 3 - completed
    assert len({item.query for item in recovered.evidence}) == 3
    assert not (
        tmp_path / "harness" / "checkpoints" / f"{recovered.run_id}.snapshot"
    ).exists()


class RawScriptedModel:
    model = "fixture"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    async def acomplete_once(self, prompt, timeout):
        self.prompts.append(prompt)
        return Response(next(self.responses))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attempts,explain_calls,success",
    [
        pytest.param(["MATCH (p:Person) DELETE p", QUERY], 1, True, id="mutation"),
        pytest.param(
            ["MATCH (p:Unknown) RETURN p", QUERY], 1, True, id="unknown-label"
        ),
        pytest.param(
            ["MATCH (p:Person) RETURN p.secret", QUERY], 1, True, id="unknown-property"
        ),
        pytest.param(
            ["MATCH (c:Company)-[:In]->(p:Person) RETURN p", QUERY],
            1,
            True,
            id="wrong-direction",
        ),
        pytest.param([QUERY + " LIMIT 101", QUERY], 1, True, id="oversized-limit"),
        pytest.param(
            ["MATCH (p:Person) RETURN p.keyword AS badAlias", QUERY],
            2,
            True,
            id="explain-failure",
        ),
        pytest.param(
            ["MATCH (p:Person) DELETE p", "MATCH (p:Person) RETURN p.secret", QUERY],
            1,
            True,
            id="two-repairs",
        ),
        pytest.param(
            ["MATCH (p:Person) DELETE p"] * 3, 0, False, id="persistent-guard-failure"
        ),
        pytest.param(
            ["MATCH (p:Person) RETURN p.keyword AS badAlias"] * 3,
            3,
            False,
            id="persistent-explain-failure",
        ),
    ],
)
async def test_text2cypher_repairs_bad_candidates(
    attempts, explain_calls, success, monkeypatch
):
    from types import SimpleNamespace

    statements = []

    def execute(cypher):
        statements.append(cypher)
        if "badAlias" in cypher:
            raise RuntimeError("mock EXPLAIN failure")

    async def live_schema(database):
        return SimpleNamespace(exec=execute), GRAPH

    model = RawScriptedModel(["查找 Person", json.dumps(SCHEMA), *attempts])
    monkeypatch.setattr(config, "harness", HarnessSettings())
    monkeypatch.setattr(tools, "live_schema", live_schema)
    monkeypatch.setattr(AtlasLLM, "from_config", lambda **kwargs: model)
    if success:
        result = await tools.text2cypher("查人员", "project", deepcopy(SCHEMA))
        assert result["success"] and result["cypher"] == QUERY + " LIMIT 100"
        assert result["repairs"] == len(attempts) - 1
        assert statements[-1] == "EXPLAIN " + result["cypher"]
    else:
        with pytest.raises(ValueError, match="三轮"):
            await tools.text2cypher("查人员", "project", deepcopy(SCHEMA))
    assert len(model.prompts) == len(attempts) + 2
    assert len(statements) == explain_calls
    assert all(statement.startswith("EXPLAIN MATCH") for statement in statements)
