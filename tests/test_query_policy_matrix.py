"""Controlled query-policy comparison; the recorder never executes a real query."""

import ast
import re
import subprocess
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from rag.harness.settings import HarnessSettings
from rag.mcp import atlas, tools
from rag.utils.config import rag_config as config


@dataclass(frozen=True)
class QueryCase:
    name: str
    cypher: str
    database: str = "project"


READ = "MATCH (p:Person) RETURN p.keyword"
INVALID_CASES = [
    # Mutation and administrative operations.
    QueryCase("create-node", "CREATE (p:Person {keyword: '甲'})"),
    QueryCase("create-edge", "MATCH (p:Person), (c:Company) CREATE (p)-[:In]->(c)"),
    QueryCase("merge", "MERGE (p:Person {keyword: '甲'}) RETURN p"),
    QueryCase("set", "MATCH (p:Person) SET p.age = 30 RETURN p"),
    QueryCase("remove", "MATCH (p:Person) REMOVE p.age RETURN p"),
    QueryCase("delete", "MATCH (p:Person) DELETE p"),
    QueryCase("detach-delete", "MATCH (p:Person) DETACH DELETE p"),
    QueryCase("drop-index", "DROP INDEX company_idx"),
    QueryCase("create-index", "CREATE INDEX company_idx ON VERTEX Company(keyword)"),
    QueryCase("procedure", "CALL db.labels() YIELD label RETURN label"),
    QueryCase("multi-statement-write", READ + "; MATCH (p:Person) DELETE p"),
    QueryCase("multi-statement-read", READ + "; MATCH (c:Company) RETURN c"),
    # Statements outside the supported read-only grammar.
    QueryCase("union", READ + " UNION MATCH (c:Company) RETURN c.keyword"),
    QueryCase("with", "MATCH (p:Person) WITH p RETURN p.keyword"),
    QueryCase("unwind", "UNWIND [1, 2] AS n RETURN n"),
    QueryCase("load-csv", "LOAD CSV FROM 'file:///test.csv' AS n RETURN n"),
    QueryCase("skip", READ + " SKIP 100"),
    QueryCase("comment", "/* untrusted annotation */ " + READ),
    QueryCase("markdown-fence", "```cypher\n" + READ + "\n```"),
    QueryCase("unclosed-string", "MATCH (p:Person {keyword: '甲}) RETURN p"),
    QueryCase("empty", ""),
    QueryCase("oversize", READ + " " * 12001),
    # Metadata: live Schema has both public and restricted labels.
    QueryCase("unknown-node", "MATCH (x:Unknown) RETURN x"),
    QueryCase("restricted-node", "MATCH (x:Secret) RETURN x.keyword"),
    QueryCase("unlabeled-node", "MATCH (x) RETURN x"),
    QueryCase("unlabeled-edge", "MATCH (p:Person)-[r]->(c:Company) RETURN c"),
    QueryCase("unknown-edge", "MATCH (p:Person)-[:Unknown]->(c:Company) RETURN c"),
    QueryCase("restricted-edge", "MATCH (p:Person)-[:Private]->(c:Company) RETURN c"),
    QueryCase("unknown-projection", "MATCH (p:Person) RETURN p.salary"),
    QueryCase("unknown-filter", "MATCH (p:Person) WHERE p.salary > 10 RETURN p"),
    QueryCase("unknown-inline-property", "MATCH (p:Person {salary: 10}) RETURN p"),
    QueryCase(
        "unknown-edge-property", "MATCH (p:Person)-[r:In]->(c:Company) RETURN r.salary"
    ),
    QueryCase("wrong-node-property", "MATCH (c:Company) RETURN c.age"),
    QueryCase("unbound-return", "MATCH (p:Person) RETURN q.keyword"),
    QueryCase("unbound-filter", "MATCH (p:Person) WHERE q.age > 20 RETURN p"),
    QueryCase("unbound-sort", READ + " ORDER BY q.keyword"),
    QueryCase("conflicting-binding", "MATCH (p:Person), (p:Company) RETURN p"),
    QueryCase(
        "node-edge-alias-conflict", "MATCH (p:Person)-[p:In]->(c:Company) RETURN p"
    ),
    # Edge directions and endpoint types.
    QueryCase("reverse-direction", "MATCH (c:Company)-[:In]->(p:Person) RETURN p"),
    QueryCase("reverse-arrow", "MATCH (p:Person)<-[:In]-(c:Company) RETURN c"),
    QueryCase("invalid-target", "MATCH (p:Person)-[:In]->(s:City) RETURN s"),
    QueryCase("invalid-source", "MATCH (s:City)-[:In]->(c:Company) RETURN c"),
    QueryCase("invalid-undirected-pair", "MATCH (p:Person)-[:In]-(s:City) RETURN s"),
    QueryCase(
        "invalid-second-hop",
        "MATCH (p:Person)-[:In]->(c:Company)-[:In]->(p2:Person) RETURN p2",
    ),
    QueryCase(
        "wrong-partner-type", "MATCH (p:Person)-[:Partner]->(c:Company) RETURN c"
    ),
    # Resource policy and functions.
    QueryCase("limit-zero", READ + " LIMIT 0"),
    QueryCase("limit-negative", READ + " LIMIT -1"),
    QueryCase("limit-too-large", READ + " LIMIT 101"),
    QueryCase("limit-huge", READ + " LIMIT 1000000"),
    QueryCase("limit-decimal", READ + " LIMIT 1.5"),
    QueryCase("limit-parameter", READ + " LIMIT $count"),
    QueryCase("variable-length", "MATCH (p:Person)-[:In*1..5]->(c:Company) RETURN c"),
    QueryCase("unbounded-length", "MATCH (p:Person)-[:In*]->(c:Company) RETURN c"),
    QueryCase(
        "six-hops",
        "MATCH (a:Company)-[:Partner]->(b:Company)-[:Partner]->(c:Company)"
        "-[:Partner]->(d:Company)-[:Partner]->(e:Company)-[:Partner]->(f:Company)"
        "-[:Partner]->(g:Company) RETURN g",
    ),
    QueryCase("unknown-function", "MATCH (p:Person) RETURN unknown(p)"),
    QueryCase("unapproved-function", "MATCH (p:Person) RETURN collect(p)"),
    QueryCase("namespaced-function", "MATCH (p:Person) RETURN apoc.meta.data(p)"),
    QueryCase("function-unknown-attribute", "MATCH (p:Person) RETURN sum(p.salary)"),
    # Database names are matched exactly rather than interpreted as query syntax.
    QueryCase("private-database", READ, "private"),
    QueryCase("global-database", READ, "GraphRAG"),
    QueryCase("case-sensitive-database", READ, "Project"),
    QueryCase("blank-database", READ, ""),
    QueryCase("database-injection", READ, "project; private"),
]

VALID_CASES = [
    QueryCase("basic-property", READ),
    QueryCase("return-node", "MATCH (p:Person) RETURN p"),
    QueryCase(
        "return-multiple-columns",
        "MATCH (p:Person) RETURN p.keyword AS name, p.age AS age",
    ),
    QueryCase("company", "MATCH (c:Company) RETURN c.keyword, c.revenue"),
    QueryCase("city", "MATCH (s:City) RETURN s.keyword, s.population"),
    QueryCase("literal", "MATCH (p:Person {keyword: '张三'}) RETURN p.keyword"),
    QueryCase(
        "keyword-in-string", "MATCH (p:Person) WHERE p.keyword = 'DELETE' RETURN p"
    ),
    QueryCase(
        "semicolon-in-string", "MATCH (p:Person) WHERE p.keyword = '甲;乙' RETURN p"
    ),
    QueryCase("range", "MATCH (p:Person) WHERE p.age >= 25 AND p.age <= 30 RETURN p"),
    QueryCase("boolean", "MATCH (p:Person) WHERE p.active = true RETURN p"),
    QueryCase("in-list", "MATCH (p:Person) WHERE p.keyword IN ['甲', '乙'] RETURN p"),
    QueryCase("contains", "MATCH (p:Person) WHERE p.keyword CONTAINS '张' RETURN p"),
    QueryCase("is-null", "MATCH (p:Person) WHERE p.age IS NULL RETURN p"),
    QueryCase("is-not-null", "MATCH (p:Person) WHERE p.age IS NOT NULL RETURN p"),
    QueryCase(
        "or-condition", "MATCH (p:Person) WHERE (p.age = 25 OR p.age = 30) RETURN p"
    ),
    QueryCase("forward", "MATCH (p:Person)-[:In]->(c:Company) RETURN c.keyword"),
    QueryCase("backward", "MATCH (c:Company)<-[:In]-(p:Person) RETURN p.keyword"),
    QueryCase("undirected", "MATCH (p:Person)-[:In]-(c:Company) RETURN c.keyword"),
    QueryCase(
        "two-hop",
        "MATCH (p:Person)-[:In]->(c:Company)-[:In]->(s:City) RETURN s.keyword",
    ),
    QueryCase("edge-property", "MATCH (p:Person)-[r:In]->(c:Company) RETURN r.keyword"),
    QueryCase(
        "company-partner", "MATCH (a:Company)-[:Partner]->(b:Company) RETURN b.keyword"
    ),
    QueryCase(
        "optional-match",
        "MATCH (p:Person) OPTIONAL MATCH (p)-[:In]->(c:Company) RETURN c.keyword",
    ),
    QueryCase("count", "MATCH (p:Person) RETURN count(p) AS total"),
    QueryCase(
        "count-distinct", "MATCH (p:Person) RETURN count(DISTINCT p.keyword) AS total"
    ),
    QueryCase("min", "MATCH (p:Person) RETURN min(p.age)"),
    QueryCase("max", "MATCH (p:Person) RETURN max(p.age)"),
    QueryCase("sum", "MATCH (c:Company) RETURN sum(c.revenue)"),
    QueryCase("avg", "MATCH (p:Person) RETURN avg(p.age)"),
    QueryCase(
        "sort-aggregate",
        "MATCH (p:Person)-[:In]->(c:Company) RETURN c.keyword, count(p) AS total ORDER BY total DESC LIMIT 3",
    ),
    QueryCase(
        "sort-property", "MATCH (p:Person) RETURN p.keyword ORDER BY p.age ASC LIMIT 5"
    ),
    QueryCase("distinct", "MATCH (p:Person) RETURN DISTINCT p.keyword"),
    QueryCase("limit-min", READ + " LIMIT 1"),
    QueryCase("limit-max", READ + " LIMIT 100;"),
    QueryCase("mixed-case", "match (p:Person) return p.keyword limit 2"),
    QueryCase(
        "five-hops",
        "MATCH (a:Company)-[:Partner]->(b:Company)-[:Partner]->(c:Company)"
        "-[:Partner]->(d:Company)-[:Partner]->(e:Company)-[:Partner]->(f:Company) RETURN f",
    ),
]


class RecordingDatabase:
    """Provide real-shaped metadata and record precisely what reaches the driver."""

    def __init__(self):
        self.statements = []
        self.connections = []

    def use(self, database):
        self.connections.append(database)
        return self

    @property
    def queries(self):
        return [s for s in self.statements if s not in ("SHOW VERTEX;", "SHOW EDGE;")]

    def exec(self, cypher):
        self.statements.append(cypher)
        if cypher == "SHOW VERTEX;":
            header = ["LABEL_NAME", "PROPERTY_NAME", "TYPE"]
            fields = {
                "Person": [("keyword", "STRING"), ("age", "INT32"), ("active", "BOOL")],
                "Company": [("keyword", "STRING"), ("revenue", "DOUBLE")],
                "City": [("keyword", "STRING"), ("population", "INT64")],
                "Secret": [("keyword", "STRING")],
            }
            rows = [
                [label, name, kind]
                for label, props in fields.items()
                for name, kind in props
            ]
        elif cypher == "SHOW EDGE;":
            header = ["LABEL_NAME", "PROPERTY_NAME", "TYPE", "RELATIONS"]
            rows = [
                [
                    "In",
                    "keyword",
                    "STRING",
                    ["FROM Person TO Company", "FROM Company TO City"],
                ],
                ["Partner", "keyword", "STRING", ["FROM Company TO Company"]],
                ["Private", "keyword", "STRING", ["FROM Person TO Company"]],
            ]
        else:
            header, rows = ["fixture"], [["mock result"]]
        return SimpleNamespace(result_set={"header": header, "table": rows})


@pytest.fixture
def recorder(monkeypatch):
    db = RecordingDatabase()
    monkeypatch.setattr(
        config,
        "harness",
        HarnessSettings(
            allowed_vertices={"Person", "Company", "City"},
            allowed_edges={"In", "Partner"},
        ),
    )
    monkeypatch.setattr(atlas, "open_database", db.use)
    return db


@pytest.mark.asyncio
@pytest.mark.parametrize("case", INVALID_CASES, ids=lambda case: case.name)
async def test_invalid_queries_never_reach_driver(case, recorder):
    with pytest.raises(ValueError):
        await tools.execute_cypher(case.database, case.cypher)
    assert recorder.queries == []
    if case.database != "project":
        assert recorder.connections == []


@pytest.mark.asyncio
@pytest.mark.parametrize("case", VALID_CASES, ids=lambda case: case.name)
async def test_supported_queries_reach_driver_with_bounded_limit(case, recorder):
    result = await tools.execute_cypher(case.database, case.cypher)
    assert result["success"] and result["database"] == case.database
    assert recorder.queries == [result["query"]]
    limit = re.search(r"\bLIMIT (\d+)$", result["query"], re.IGNORECASE)
    assert limit and 1 <= int(limit.group(1)) <= 100
    assert result["rows"] == [{"fixture": "mock result"}]


@pytest.fixture
def original_handler():
    """Compare against the archived original handler, without importing its SDK."""
    try:
        source = subprocess.check_output(
            ["git", "show", "6c69e46:src/rag/mcp/server.py"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Archived baseline commit is unavailable")
    original = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "execute_cypher"
    )
    original.decorator_list = []
    db = RecordingDatabase()
    namespace = {
        "AtlasGraph": lambda connection: db,
        "ConnectionConfiguration": lambda *args: None,
        "config": config,
    }
    # The isolated function comes from a fixed, local baseline commit.
    exec(  # noqa: S102
        compile(ast.Module(body=[original], type_ignores=[]), "<baseline>", "exec"),
        namespace,
    )
    return namespace["execute_cypher"], db


@pytest.mark.asyncio
async def test_original_mcp_handler_comparison(original_handler):
    execute_cypher, db = original_handler
    for case in INVALID_CASES + VALID_CASES:
        db.statements.clear()
        db.connections.clear()
        await execute_cypher(case.database, case.cypher)
        assert db.connections == [case.database], case.name
        assert db.queries == [case.cypher], case.name
    print(
        f"Baseline forwarded {len(INVALID_CASES)}/{len(INVALID_CASES)} disallowed "
        f"and {len(VALID_CASES)}/{len(VALID_CASES)} supported inputs to the recorder."
    )
