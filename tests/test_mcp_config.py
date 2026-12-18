"""Tests for portable MCP configuration output."""

from __future__ import annotations

import json
from pathlib import Path


def test_stdio_config_is_deterministic_and_has_no_credentials(tmp_path: Path):
    from graphify.mcp_config import build_mcp_config

    graph = tmp_path / "folder with spaces" / "graph.json"
    first = build_mcp_config(graph, command="graphify-mcp")
    second = build_mcp_config(graph, command="graphify-mcp")

    assert first == second
    encoded = json.dumps(first).lower()
    assert "api_key" not in encoded
    assert "token" not in encoded
    assert first["mcpServers"]["graphify"]["args"] == [str(graph.resolve())]


def test_http_config_contains_endpoint_only():
    from graphify.mcp_config import build_mcp_config

    config = build_mcp_config(transport="http", host="127.0.0.1", port=8090, path="mcp")
    assert config == {"mcpServers": {"graphify": {"url": "http://127.0.0.1:8090/mcp"}}}


def test_example_config_is_credential_free():
    example = json.loads(Path(".mcp.example.json").read_text(encoding="utf-8"))
    encoded = json.dumps(example).lower()
    assert "api_key" not in encoded
    assert "password" not in encoded
