from types import SimpleNamespace


class Graph:
    def __init__(self, stream):
        self.stream = stream

    def exec(self, cypher):
        print(cypher, file=self.stream, flush=True)
        if cypher == "SHOW VERTEX;":
            header = ["LABEL_NAME", "PROPERTY_NAME", "TYPE"]
            rows = [["Entity", "keyword", "STRING"], ["Hidden", "keyword", "STRING"]]
        elif cypher == "SHOW EDGE;":
            header = ["LABEL_NAME", "PROPERTY_NAME", "TYPE", "RELATIONS"]
            rows = [
                [
                    "Relation",
                    "keyword",
                    "STRING",
                    ["FROM Entity TO Entity", "FROM Entity TO Hidden"],
                ]
            ]
        elif cypher.startswith("EXPLAIN"):
            if "badAlias" in cypher:
                raise ValueError("invalid alias")
            header, rows = ["plan"], [["ok"]]
        elif cypher.startswith("MATCH p="):
            header = ["labels", "nodes", "relations", "keywords"]
            rows = [[["Entity", "Entity"], ["甲", "乙"], ["Relation"], ["合作"]]]
        else:
            header, rows = ["keyword"], [["甲"]]
        return SimpleNamespace(result_set={"header": header, "table": rows})
