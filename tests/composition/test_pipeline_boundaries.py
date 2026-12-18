"""Composition checks for the public scan-to-query pipeline.

These tests deliberately cross module boundaries and use a temporary corpus and
output directory.  They are not unit tests for any single pipeline stage.
"""

from __future__ import annotations

import json
from pathlib import Path

from graphify.analyze import god_nodes, suggest_questions, surprising_connections
from graphify.build import build_from_json
from graphify.cluster import cluster, score_all
from graphify.detect import detect
from graphify.export import to_json
from graphify.extract import extract
from graphify.report import generate
from graphify.serve import _load_graph, _query_graph_text


def _write_corpus(root: Path) -> None:
    (root / "models.py").write_text(
        "class Model:\n    pass\n",
        encoding="utf-8",
    )
    (root / "service.py").write_text(
        "from models import Model\n\n\ndef run() -> Model:\n    return Model()\n",
        encoding="utf-8",
    )


def _run_pipeline(corpus: Path, output: Path) -> tuple[int, int, str]:
    output.mkdir()
    detection = detect(
        corpus,
        cache_root=output / "cache",
        gitignore=False,
    )
    code_files = [Path(path) for path in detection["files"]["code"]]
    extraction = extract(
        code_files,
        cache_root=output / "cache",
        root=corpus,
        parallel=False,
    )
    graph = build_from_json(extraction, root=corpus)
    communities = cluster(graph)
    cohesion_scores = score_all(graph, communities)
    labels = {cid: f"Community {cid}" for cid in communities}
    questions = suggest_questions(graph, communities, labels)
    report = generate(
        graph,
        communities,
        cohesion_scores,
        labels,
        god_nodes(graph),
        surprising_connections(graph, communities),
        detection,
        {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
        str(corpus),
        suggested_questions=questions,
    )

    graph_path = output / "graph.json"
    assert to_json(
        graph,
        communities,
        str(graph_path),
        community_labels=labels,
    )
    loaded = _load_graph(str(graph_path))
    query = _query_graph_text(
        loaded,
        "What calls run?",
        depth=2,
        token_budget=1000,
        graph_path=str(graph_path),
    )

    data = json.loads(graph_path.read_text(encoding="utf-8"))
    assert data["nodes"]
    assert data["links"]
    assert "God Nodes" in report
    assert "run" in query
    return graph.number_of_nodes(), graph.number_of_edges(), query


def test_pipeline_crosses_scan_build_report_export_and_query_boundaries(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    nodes, edges, query = _run_pipeline(corpus, tmp_path / "output")

    assert nodes >= 2
    assert edges >= 1
    assert "Traversal:" in query


def test_pipeline_repeated_runs_keep_graph_shape_and_query_result_stable(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    first = _run_pipeline(corpus, tmp_path / "first")
    second = _run_pipeline(corpus, tmp_path / "second")

    assert first[:2] == second[:2]
    # Query output carries graph provenance in its header; compare the
    # semantic traversal separately from the run-specific output path.
    assert first[2].split("\n", 1)[1] == second[2].split("\n", 1)[1]
    assert "/first/graph.json" in first[2]
    assert "/second/graph.json" in second[2]
