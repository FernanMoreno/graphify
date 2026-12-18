"""In-process MCP contract tests for client-neutral operations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("starlette")

from starlette.testclient import TestClient

from graphify import serve as serve_mod


_INIT = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26", "capabilities": {},
        "clientInfo": {"name": "generic-mcp-client", "version": "1"},
    },
}
_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _call(client, headers, name, arguments, rid):
    response = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": rid, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert response.status_code == 200
    return response.json()["result"]


def test_mcp_lists_neutral_semantic_and_embedding_tools_and_executes_flow(tmp_path: Path):
    graph = {
        "directed": True,
        "nodes": [{"id": "a", "label": "Alpha"}],
        "edges": [],
    }
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    source = tmp_path / "note.md"
    source.write_text("alpha source", encoding="utf-8")
    app = serve_mod._build_http_app(str(graph_path), json_response=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        initialized = client.post("/mcp", headers=_HEADERS, json=_INIT)
        headers = {**_HEADERS, "mcp-session-id": initialized.headers["mcp-session-id"]}
        client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}).json()
        names = {tool["name"] for tool in tools["result"]["tools"]}
        assert {
            "graphify_capabilities",
            "prepare_semantic_extraction",
            "submit_semantic_extraction",
            "apply_semantic_extraction",
            "embedding_prepare",
        } <= names
        listed = json.dumps(tools["result"]["tools"], ensure_ascii=False).lower()
        assert "anthropic_api_key" not in listed
        assert "openai_api_key" not in listed
        prepared = json.loads(_call(client, headers, "prepare_semantic_extraction", {
            "target": str(source), "graph_path": str(graph_path),
            "jobs_root": str(tmp_path / "jobs"),
        }, 3)["content"][0]["text"])
        operation_id = prepared["operation_id"]
        submitted = json.loads(_call(client, headers, "submit_semantic_extraction", {
            "operation_id": operation_id,
            "jobs_root": str(tmp_path / "jobs"),
            "client": {"name": "generic"}, "model": {"id": "model"},
            "result": {"nodes": [{"id": "note", "label": "Note", "source_file": "note.md"}], "edges": [], "hyperedges": []},
        }, 4)["content"][0]["text"])
        assert submitted["client"]["name"] == "generic"
        applied = json.loads(_call(client, headers, "apply_semantic_extraction", {
            "operation_id": operation_id, "jobs_root": str(tmp_path / "jobs"), "graph_path": str(graph_path),
        }, 5)["content"][0]["text"])
        assert applied["status"] == "applied"


def test_mcp_semantic_error_does_not_kill_server(tmp_path: Path):
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"directed": True, "nodes": [], "edges": []}), encoding="utf-8")
    app = serve_mod._build_http_app(str(graph), json_response=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        init = client.post("/mcp", headers=_HEADERS, json=_INIT)
        headers = {**_HEADERS, "mcp-session-id": init.headers["mcp-session-id"]}
        client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        failed = _call(client, headers, "apply_semantic_extraction", {
            "operation_id": "sem-000000000000000000000000", "graph_path": str(graph), "jobs_root": str(tmp_path / "jobs"),
        }, 2)
        assert "error" in failed["content"][0]["text"].lower()
        assert "Nodes: 0" in _call(client, headers, "graph_stats", {}, 3)["content"][0]["text"]
