"""Tests for deterministic retrieval evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


def _graph(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    graph = nx.DiGraph()
    graph.add_node("a", label="Authentication", source_file="auth.md", community=0)
    graph.add_node("b", label="Database", source_file="db.md", community=0)
    graph.add_edge("a", "b", relation="uses")
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    return path


def test_metrics_report_recall_mrr_and_ndcg(tmp_path: Path):
    from graphify.retrieval_eval import evaluate_retrieval

    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps({
        "protocol": "graphify.retrieval-dataset.v1",
        "cases": [{
            "id": "auth",
            "query": "authentication",
            "expected_node_ids": ["a"],
            "category": "document-concept",
        }],
    }), encoding="utf-8")
    report = evaluate_retrieval(_graph(tmp_path), dataset, strategies=["lexical"], k_values=[1, 2])

    metrics = report["strategies"]["lexical"]["k@1"]
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg"] == 1.0
    assert report["dataset_protocol"] == "graphify.retrieval-dataset.v1"
    assert report["strategies"]["lexical"]["categories"]["document-concept"]["cases"] == 1
    assert report["strategies"]["lexical"]["categories"]["document-concept"]["k@1"]["recall"] == 1.0


def test_missing_embedding_is_incomplete_not_zero_quality(tmp_path: Path):
    from graphify.retrieval_eval import evaluate_retrieval

    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps({
        "protocol": "graphify.retrieval-dataset.v1",
        "cases": [{
            "id": "auth", "query": "authentication", "expected_node_ids": ["a"],
            "category": "document-concept",
        }],
    }), encoding="utf-8")
    report = evaluate_retrieval(_graph(tmp_path), dataset, strategies=["embedding"], k_values=[1])

    assert report["complete"] is False
    assert report["strategies"]["embedding"]["status"] == "incomplete"
    assert report["strategies"]["embedding"]["fallback_count"] == 1


def test_retrieval_benchmark_cli_writes_json_and_markdown(tmp_path: Path, monkeypatch):
    from graphify.cli import dispatch_command

    graph = _graph(tmp_path)
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps({
        "protocol": "graphify.retrieval-dataset.v1",
        "cases": [{
            "id": "auth", "query": "authentication", "expected_node_ids": ["a"],
            "category": "document-concept",
        }],
    }), encoding="utf-8")
    result = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    monkeypatch.setattr("sys.argv", [
        "graphify", "benchmark", "retrieval", "--graph", str(graph),
        "--dataset", str(dataset), "--strategies", "lexical", "--k", "1",
        "--json", str(result), "--md", str(markdown),
    ])
    dispatch_command("benchmark")
    assert json.loads(result.read_text(encoding="utf-8"))["complete"] is True
    markdown_text = markdown.read_text(encoding="utf-8")
    assert "Graphify Retrieval Evaluation" in markdown_text
    assert "coverage: source=" in markdown_text
    assert "category document-concept: complete" in markdown_text
