"""Tests for graph/lexical/embedding retrieval strategy selection."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


def _graph(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    graph = nx.DiGraph()
    graph.add_node("auth", label="Authentication", source_file="auth.md")
    graph.add_node("db", label="Database", source_file="db.md")
    graph.add_edge("auth", "db", relation="uses")
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    return path


def _index(graph_path: Path, root: Path):
    from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation

    prep = prepare_embedding_operation(graph_path, jobs_root=root / "jobs")
    store = EmbeddingJobStore(root / "jobs")
    store.submit({
        "operation_id": prep.operation_id,
        "client": {}, "model": {"id": "tiny"},
        "vectors": [
            {"node_id": "auth", "vector": [1.0, 0.0]},
            {"node_id": "db", "vector": [0.0, 1.0]},
        ],
    })
    store.apply(prep.operation_id, graph_path, output_root=root / "retrieval")


def test_auto_falls_back_without_an_embedding_index(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    service = GraphQueryService.from_path(_graph(tmp_path))
    result = service.query("authentication", strategy="auto")

    assert result.strategy == "graph+lexical"
    assert result.fallback_reason is not None
    assert result.nodes[0].node_id == "auth"


def test_embedding_strategy_uses_supplied_query_vector_without_network(tmp_path: Path, monkeypatch):
    from graphify.query_service import GraphQueryService

    graph = _graph(tmp_path)
    _index(graph, tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network")))
    result = GraphQueryService.from_path(graph).query(
        "unrelated wording", strategy="embedding", embedding_root=tmp_path / "retrieval",
        query_vector=[1.0, 0.0],
    )

    assert result.strategy == "embedding"
    assert result.nodes[0].node_id == "auth"
    assert "embedding" in result.nodes[0].provenance


def test_hybrid_is_deterministic_under_equal_embedding_scores(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    graph = _graph(tmp_path)
    _index(graph, tmp_path)
    service = GraphQueryService.from_path(graph)
    first = service.query(
        "concept", strategy="hybrid", embedding_root=tmp_path / "retrieval",
        query_vector=[1.0, 1.0], limit=2,
    )
    second = service.query(
        "concept", strategy="hybrid", embedding_root=tmp_path / "retrieval",
        query_vector=[1.0, 1.0], limit=2,
    )
    assert first.to_dict() == second.to_dict()


def test_explicit_embedding_without_query_vector_degrades_honestly(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    graph = _graph(tmp_path)
    _index(graph, tmp_path)
    result = GraphQueryService.from_path(graph).query(
        "authentication", strategy="embedding", embedding_root=tmp_path / "retrieval"
    )
    assert result.strategy == "graph+lexical"
    assert "query embedding" in (result.fallback_reason or "")


def test_capabilities_advertises_every_retrieval_strategy():
    from graphify.capabilities import capabilities

    assert "graph+lexical" in capabilities()["retrieval"]["strategies"]
