"""Expose Verity to Claude (or any MCP client): ``python -m verity mcp``."""
from __future__ import annotations

from typing import Optional

from .engine import Engine
from .tools import SYSTEM_PROMPT, build_tools


def build_server(engine: Optional[Engine] = None):
    try:
        try:
            from mcp.server.mcpserver import MCPServer as Server  # SDK 2.x
        except ImportError:
            from mcp.server.fastmcp import FastMCP as Server  # SDK 1.x
    except ImportError as exc:
        raise SystemExit("The MCP server needs the SDK: pip install mcp") from exc
    server = Server("verity", instructions=SYSTEM_PROMPT)
    for fn in build_tools(engine or Engine(), source="mcp").values():
        server.tool()(fn)
    return server


def main() -> None:
    build_server().run()
