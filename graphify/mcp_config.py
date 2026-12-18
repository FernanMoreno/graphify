"""Portable, credential-free MCP registration metadata."""

from __future__ import annotations

import shutil
from pathlib import Path


def build_mcp_config(
    graph_path: str | Path | None = None,
    *,
    transport: str = "stdio",
    command: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    path: str = "/mcp",
) -> dict:
    """Return deterministic configuration for any MCP-compatible client."""
    if transport not in {"stdio", "http"}:
        raise ValueError("transport must be stdio or http")
    graph = str(Path(graph_path).resolve()) if graph_path is not None else None
    if transport == "stdio":
        executable = command or shutil.which("graphify-mcp") or "graphify-mcp"
        args = [graph] if graph else []
        return {"mcpServers": {"graphify": {"command": executable, "args": args}}}
    clean_path = "/" + path.strip("/") if path.strip("/") else "/mcp"
    return {"mcpServers": {"graphify": {"url": f"http://{host}:{int(port)}{clean_path}"}}}
