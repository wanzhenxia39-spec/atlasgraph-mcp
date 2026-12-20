from typing import Dict, Set, Tuple, List
import json
from pathlib import Path
from pydantic import BaseModel
from rag.schema.schema import Schema


class PropertyModel(BaseModel):
    property: str
    explain: str = ""
    type: str


class VertexModel(BaseModel):
    label: str
    explain: str = ""
    properties: List[PropertyModel] = []


class RelationModel(BaseModel):
    from_key: str
    to_key: str


class EdgeModel(BaseModel):
    label: str
    explain: str = ""
    relations: List[RelationModel]
    properties: List[PropertyModel] = []


class GraphSchemaModel(BaseModel):
    vertices: List[VertexModel] = []
    edges: List[EdgeModel] = []


class GraphSchema:
    def __init__(self, graph_schema: GraphSchemaModel) -> None:
        self.vertices = {vertex.label: vertex for vertex in graph_schema.vertices}
        self.edges = {edge.label: edge for edge in graph_schema.edges}
        if len(self.vertices) != len(graph_schema.vertices) or len(self.edges) != len(graph_schema.edges):
            raise ValueError("Schema 中存在重复的点或边标签")
        self.graph_schema = graph_schema
        self.canonical_edge_labels: Set[Tuple[str, str, str]] = set()
        for edge in graph_schema.edges:
            for relation in edge.relations:
                if relation.from_key not in self.vertices or relation.to_key not in self.vertices:
                    raise ValueError(f"关系 {edge.label} 引用了未知节点类型")
                self.canonical_edge_labels.add((relation.from_key, edge.label, relation.to_key))

    def validate_relation(self, source: str, edge: str, target: str) -> None:
        if (source, edge, target) not in self.canonical_edge_labels:
            raise ValueError(f"Schema 中不存在关系 ({source})-[:{edge}]->({target})")

    def restrict(
        self, vertices: frozenset[str] | None, edges: frozenset[str] | None
    ) -> "GraphSchema":
        allowed = self.vertices.keys() if vertices is None else self.vertices.keys() & vertices
        model = GraphSchemaModel(vertices=[v for k, v in self.vertices.items() if k in allowed])
        for label, edge in self.edges.items():
            if edges is not None and label not in edges:
                continue
            relations = [
                r for r in edge.relations if r.from_key in allowed and r.to_key in allowed
            ]
            if relations:
                model.edges.append(edge.model_copy(update={"relations": relations}))
        return GraphSchema(model)

    def validate_subset(self, subset: "GraphSchema") -> None:
        """Check model-selected labels, directions and property types against live metadata."""
        if not subset.vertices:
            raise ValueError("Schema 缺少可用的节点标签")
        for supplied, actual in ((subset.vertices, self.vertices), (subset.edges, self.edges)):
            for label, item in supplied.items():
                if label not in actual:
                    raise ValueError(f"未知或未授权的标签 {label}")
                properties = {p.property: p.type for p in actual[label].properties}
                for prop in item.properties:
                    if properties.get(prop.property) != prop.type:
                        raise ValueError(f"Schema 属性不匹配 {label}.{prop.property}")
        for relation in subset.canonical_edge_labels:
            self.validate_relation(*relation)

    @staticmethod
    def from_json(schema_dict: Dict) -> "GraphSchema":
        return GraphSchema(GraphSchemaModel(**schema_dict))

    @staticmethod
    def from_json_file(file_path: Path | str) -> "GraphSchema":
        if isinstance(file_path, str):
            file_path = Path(file_path)
        with open(file_path, "r") as f:
            schema_dict = json.load(f)
        return GraphSchema(GraphSchemaModel(**schema_dict))

    @staticmethod
    def from_str(schema_str: str) -> "GraphSchema":
        schema_dict = json.loads(schema_str)
        return GraphSchema(GraphSchemaModel(**schema_dict))

    def to_schema(self) -> Schema:
        return Schema(
            {
                "vertices": {
                    vertex.label: [property.property for property in vertex.properties]
                    for vertex in self.graph_schema.vertices
                },
                "edges": {
                    edge.label: {
                        "relations": [
                            {"from_key": relation.from_key, "to_key": relation.to_key}
                            for relation in edge.relations
                        ],
                        "properties": [
                            property.property for property in edge.properties
                        ],
                    }
                    for edge in self.graph_schema.edges
                },
            }
        )

    def __str__(self) -> str:
        return self.graph_schema.model_dump_json()

    @property
    def schema_str(self) -> str:
        return str(self)


DEFAULT_GRAPH_SCHEMA = GraphSchema(
    GraphSchemaModel(
        vertices=[
            VertexModel(
                label="Entity",
                explain="点实体标签",
                properties=[
                    PropertyModel(
                        property="keyword", explain="点实体名", type="string"
                    ),
                    PropertyModel(
                        property="description", explain="点实体的描述", type="string"
                    ),
                ],
            )
        ],
        edges=[
            EdgeModel(
                label="Relation",
                explain="边实体标签",
                relations=[RelationModel(from_key="Entity", to_key="Entity")],
                properties=[
                    PropertyModel(
                        property="keyword", explain="边实体名", type="string"
                    ),
                    PropertyModel(
                        property="description", explain="边实体的描述", type="string"
                    ),
                ],
            )
        ],
    )
)
