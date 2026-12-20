"""A deliberately small, read-only Cypher grammar shared by the host and server."""

from lark import Lark, Tree, UnexpectedInput

from rag.harness.settings import HarnessSettings
from rag.schema.graph_schema import GraphSchema

# Parse the entire statement. Unknown clauses, procedures, dynamic identifiers,
# arbitrary functions, comments and stacked statements have no production.
_PARSER = Lark(
    r"""
    start: match (["OPTIONAL"i] match)* "RETURN"i ["DISTINCT"i] projection ("," projection)* order? limit? ";"?
    match: "MATCH"i path ("," path)* ["WHERE"i condition]
    path: node (edge node)*
    node: "(" variable? label? props? ")"
    edge: "-" link "->" -> forward
        | "<-" link "-" -> backward
        | "-" link "-"  -> undirected
    link: "[" variable? label props? "]"
    variable: NAME
    label: ":" NAME
    props: "{" pair ("," pair)* "}"
    pair: NAME ":" literal
    ?condition: predicate (("AND"i|"OR"i) predicate)*
    ?predicate: "(" condition ")" | value OP value | value "IN"i "[" literal ("," literal)* "]"
              | value "IS"i ["NOT"i] "NULL"i | value "CONTAINS"i value
    projection: value ["AS"i alias]
    alias: NAME
    ?value: ref | literal | function
    function: NAME "(" ["DISTINCT"i] (ref | literal | "*") ")"
    ref: NAME ["." NAME]
    ?literal: STRING | SIGNED_NUMBER | "true"i | "false"i | "null"i
    order: "ORDER"i "BY"i value ["ASC"i|"DESC"i] ("," value ["ASC"i|"DESC"i])*
    limit: "LIMIT"i INT
    NAME: /[^\W\d]\w*/
    STRING: /"(?:[^"\\\x00-\x1f]|\\["'\\nrt])*"|'(?:[^'\\\x00-\x1f]|\\["'\\nrt])*'/
    OP: "<>" | "<=" | ">=" | "=" | ">" | "<"
    %import common.INT
    %import common.SIGNED_NUMBER
    %import common.WS
    %ignore WS
    """,
    parser="lalr",
    maybe_placeholders=False,
)
_FUNCTIONS = {"count", "min", "max", "sum", "avg", "date", "datetime", "type", "label", "id"}


def _name(pattern: Tree, field: str) -> str | None:
    node = next(pattern.find_data(field), None)
    return str(node.children[0]) if node is not None else None


def _check_properties(label: str, fields: list[str], properties: set[str]) -> None:
    for field in fields:
        if field not in properties:
            raise ValueError(f"Schema 中不存在属性 {label}.{field}")


def _check_patterns(tree: Tree, graph: GraphSchema, max_depth: int) -> dict:
    bindings = {}

    def bind(pattern: Tree, kind: str) -> str:
        variable = _name(pattern, "variable")
        label = _name(pattern, "label")
        if variable in bindings:
            old_kind, old_label = bindings[variable]
            if old_kind != kind or (label and old_label != label):
                raise ValueError(f"变量 {variable} 的类型冲突")
            label = old_label
        labels = graph.vertices if kind == "node" else graph.edges
        if not label or label not in labels:
            raise ValueError(f"查询需要 Schema 中明确授权的标签，收到 {label}")
        if variable:
            bindings[variable] = (kind, label)
        fields = [str(pair.children[0]) for pair in pattern.find_data("pair")]
        _check_properties(label, fields, {p.property for p in labels[label].properties})
        return label

    hops = 0
    for path in tree.find_data("path"):
        source = bind(path.children[0], "node")
        for direction, node in zip(path.children[1::2], path.children[2::2], strict=True):
            hops += 1
            if hops > max_depth:
                raise ValueError("Cypher 关系数量超过遍历深度上限")
            edge = bind(direction, "edge")
            target = bind(node, "node")
            reverse = (target, edge, source)
            if direction.data == "backward":
                graph.validate_relation(*reverse)
            elif direction.data != "undirected" or reverse not in graph.canonical_edge_labels:
                graph.validate_relation(source, edge, target)
            source = target
    return bindings


def guard_cypher(cypher: str, graph: GraphSchema, limits: HarnessSettings) -> str:
    """Validate a single MATCH query and return the exact bounded query to execute."""
    if not isinstance(cypher, str) or not 1 <= len(cypher) <= 12000:
        raise ValueError("Cypher 为空或过长")
    try:
        tree = _PARSER.parse(cypher)
    except UnexpectedInput as exc:
        raise ValueError(
            f"仅支持单条只读 MATCH ... RETURN 查询，第 {exc.line} 行第 {exc.column} 列不符合语法"
        ) from None

    bindings = _check_patterns(tree, graph, limits.max_depth)
    for function in tree.find_data("function"):
        if function.children[0].lower() not in _FUNCTIONS:
            raise ValueError("Cypher 函数未授权")
    order_aliases = {alias.children[0] for alias in tree.find_data("alias")}
    for clause in tree.children:
        for ref in clause.find_data("ref"):
            name, *fields = ref.children
            if clause.data == "order" and name in order_aliases and not fields:
                continue
            if name not in bindings:
                raise ValueError(f"未声明的变量 {name}")
            kind, label = bindings[name]
            labels = graph.vertices if kind == "node" else graph.edges
            _check_properties(label, fields, {p.property for p in labels[label].properties})

    query = cypher.strip().removesuffix(";").rstrip()
    limit = next(tree.find_data("limit"), None)
    if limit is None:
        return f"{query} LIMIT {limits.max_rows}"
    if not 1 <= int(limit.children[0]) <= limits.max_rows:
        raise ValueError(f"LIMIT 必须在 1 到 {limits.max_rows} 之间")
    return query
