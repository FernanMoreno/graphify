"""MCP-neutral embedding operation adapter tests."""

from __future__ import annotations

from pathlib import Path


def test_embedding_mcp_client_round_trip(tmp_path: Path):
    from graphify.embedding_mcp import embedding_apply, embedding_prepare, embedding_submit
    from tests.test_embeddings import _graph

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    output = tmp_path / "retrieval"
    preparation = embedding_prepare({"graph_path": str(graph), "jobs_root": str(jobs)})
    embedding_submit({
        "operation_id": preparation["operation_id"],
        "jobs_root": str(jobs),
        "client": {"name": "any"},
        "model": {"id": "m"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })
    applied = embedding_apply({
        "operation_id": preparation["operation_id"],
        "jobs_root": str(jobs),
        "graph_path": str(graph),
        "output_root": str(output),
    })
    assert applied["status"] == "applied"
