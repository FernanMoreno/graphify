"""MCP-facing semantic operations without requiring an MCP client SDK."""

from __future__ import annotations

from pathlib import Path


def test_semantic_mcp_round_trip_is_provider_and_client_neutral(tmp_path: Path):
    from graphify.semantic_mcp import semantic_apply, semantic_prepare, semantic_submit

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "intro.md").write_text("Portable MCP source", encoding="utf-8")
    jobs = tmp_path / "jobs"
    graph = tmp_path / "graph.json"

    prepared = semantic_prepare({
        "target": ".",
        "project_path": str(tmp_path),
        "graph_path": str(graph),
        "jobs_root": str(jobs),
    })
    submitted = semantic_submit({
        "operation_id": prepared["operation_id"],
        "jobs_root": str(jobs),
        "client": {"name": "whatever-mcp-client", "version": "1"},
        "model": {"provider": "any", "id": "local-model"},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    })
    applied = semantic_apply({
        "operation_id": prepared["operation_id"],
        "jobs_root": str(jobs),
        "graph_path": str(graph),
        "root": str(tmp_path),
    })

    assert submitted["client"]["name"] == "whatever-mcp-client"
    assert applied["status"] == "applied"


def test_semantic_mcp_accepts_complete_submission_object(tmp_path: Path):
    from graphify.semantic_mcp import semantic_prepare, semantic_submit

    source = tmp_path / "note.md"
    source.write_text("MCP", encoding="utf-8")
    jobs = tmp_path / "jobs"
    prepared = semantic_prepare({"target": str(source), "jobs_root": str(jobs)})
    payload = semantic_submit({
        "jobs_root": str(jobs),
        "operation_id": prepared["operation_id"],
        "submission": {
            "operation_id": prepared["operation_id"],
            "client": {"name": "client"},
            "model": {"id": "model"},
            "result": {"nodes": [], "edges": [], "hyperedges": []},
        },
    })
    assert payload["model"]["id"] == "model"


def test_semantic_mcp_target_only_uses_nearest_project_graph(tmp_path: Path, monkeypatch):
    from graphify.query_service import GraphQueryService
    from graphify.semantic_mcp import semantic_prepare

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "intro.md").write_text("MCP", encoding="utf-8")
    graph = tmp_path / "graphify-out" / "graph.json"
    graph.parent.mkdir()
    graph.write_text(
        '{"directed": true, "nodes": [{"id": "existing", "label": "Existing"}], "links": []}',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    prepared = semantic_prepare({"target": "docs"})

    assert prepared["graph_fingerprint"] == GraphQueryService.from_path(graph).graph_fingerprint
    assert (tmp_path / "graphify-out" / "semantic-jobs" / prepared["operation_id"] / "request.json").is_file()


def test_semantic_mcp_target_only_apply_checks_source_freshness(tmp_path: Path, monkeypatch):
    import pytest

    from graphify.semantic_mcp import semantic_apply, semantic_prepare, semantic_submit
    from graphify.semantic_protocol import SemanticProtocolError

    docs = tmp_path / "docs"
    docs.mkdir()
    source = docs / "intro.md"
    source.write_text("before", encoding="utf-8")
    graph = tmp_path / "graphify-out" / "graph.json"
    graph.parent.mkdir()
    graph.write_text(
        '{"directed": true, "nodes": [], "links": []}', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    prepared = semantic_prepare({"target": "docs"})
    semantic_submit({
        "target": "docs",
        "operation_id": prepared["operation_id"],
        "model": "model",
        "result": {
            "nodes": [{"id": "intro", "label": "Intro", "source_file": "docs/intro.md"}],
            "edges": [],
            "hyperedges": [],
        },
    })
    source.write_text("after", encoding="utf-8")

    with pytest.raises(SemanticProtocolError, match="source changed"):
        semantic_apply({
            "target": "docs",
            "operation_id": prepared["operation_id"],
            "model": "model",
        })
