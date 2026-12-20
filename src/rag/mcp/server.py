"""The standalone and FastAPI SSE apps use the same isolated entry points."""

import argparse
from functools import wraps
from inspect import signature

import uvicorn
from mcp.server.fastmcp import FastMCP

from rag.harness.sandbox import run_tool
from rag.mcp.tools import TOOLS
from rag.utils.config import rag_config as config

mcp = FastMCP("rag")


def _register(fn):
    params = signature(fn)

    @wraps(fn)
    async def isolated(*args, **kwargs):
        arguments = params.bind(*args, **kwargs).arguments
        return await run_tool(fn.__name__, arguments)

    return mcp.tool()(isolated)


get_schema = _register(TOOLS["get_schema"])
text2cypher = _register(TOOLS["text2cypher"])
execute_cypher = _register(TOOLS["execute_cypher"])
get_multi_hop_paths = _register(TOOLS["get_multi_hop_paths"])


starlette_app = mcp.sse_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AtlasGraph MCP Server")
    parser.add_argument("--rag_config", default="/root/rag/config/config.yaml")
    args = parser.parse_args()
    config.set_rag_server_path(args.rag_config, init_global_base=False)
    uvicorn.run(starlette_app, host="0.0.0.0", port=config.mcp_port)
