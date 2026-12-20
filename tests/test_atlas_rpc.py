"""Optional SDK contract test. Only a local gRPC stand-in receives queries."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rag.harness import sandbox
from rag.harness.settings import HarnessSettings
from rag.utils.config import rag_config as config


@pytest.mark.asyncio
async def test_sdk_worker_cancels_only_its_running_query(monkeypatch, tmp_path):
    sdk = pytest.importorskip("driver3")
    grpc = pytest.importorskip("grpc")
    from driver3.grpc_build import (
        common_pb2,
        graph_query_pb2,
        graph_query_pb2_grpc,
        graph_system_pb2_grpc,
    )
    from driver3.grpc_build import graph_system_pb2 as system

    class Graph(
        graph_query_pb2_grpc.GraphQueryServicer,
        graph_system_pb2_grpc.GraphSystemServicer,
    ):
        running = None
        killed = None
        rpc_cancelled = threading.Event()

        def Authenticate(self, request, context):
            return common_pb2.AuthenticateResponse(token=b"test")

        SetGraph = Authenticate

        def Exec(self, request, context):
            if request.statement.startswith("SHOW"):
                header, table = [], []
                if "VERTEX" in request.statement:
                    header = ["LABEL_NAME", "PROPERTY_NAME", "TYPE"]
                    table = [["Entity", "keyword", "STRING"]]
                return graph_query_pb2.ExecResponse(
                    result=json.dumps(
                        {
                            "edgeCount": 0,
                            "edgeSet": [],
                            "errors": [],
                            "profile": {},
                            "resultSet": {"header": header, "table": table},
                            "vertexCount": 0,
                            "resultCount": len(table),
                            "vertexSet": {},
                        }
                    )
                )
            self.running = system.QueryInfo(
                id=19, state=system.RUNNING, desc=request.statement
            )
            context.add_callback(self.rpc_cancelled.set)
            self.rpc_cancelled.wait(5)
            return graph_query_pb2.ExecResponse()

        def ListQueries(self, request, context):
            return system.ListQueriesResponse(queries=[self.running])

        def KillQuery(self, request, context):
            self.killed = request.query_id
            return system.KillQueryResponse(killed_query=self.running)

    graph = Graph()
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    graph_query_pb2_grpc.add_GraphQueryServicer_to_server(graph, server)
    graph_system_pb2_grpc.add_GraphSystemServicer_to_server(graph, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        # Make an optional, locally installed wheel visible to the isolated interpreter.
        root = Path(next(iter(sdk.__path__))).parent
        script = tmp_path / "test_worker.py"
        script.write_text(
            f"import sys, runpy\nsys.path.insert(0, {str(root)!r})\n"
            f"runpy.run_path({str(sandbox._WORKER)!r}, run_name='__main__')\n"
        )
        monkeypatch.setattr(sandbox, "_WORKER", script)
        monkeypatch.setattr(config, "graph_url", f"127.0.0.1:{port}")
        monkeypatch.setattr(config, "harness", HarnessSettings(db_timeout_s=1))
        with pytest.raises(TimeoutError, match="kill_confirmed"):
            await sandbox.run_tool(
                "execute_cypher",
                {"database": "project", "cypher": "MATCH (n:Entity) RETURN n.keyword"},
            )
        assert graph.rpc_cancelled.wait(1)
        assert graph.killed == 19
    finally:
        server.stop(0).wait(2)
