"""Tests for the provider-neutral semantic CLI transport."""

from __future__ import annotations

import json
from pathlib import Path


def test_semantic_cli_prepare_submit_apply(tmp_path: Path, capsys):
    from graphify.semantic_cli import run_semantic_cli

    source = tmp_path / "docs" / "intro.md"
    source.parent.mkdir()
    source.write_text("Graphify", encoding="utf-8")
    graph = tmp_path / "graph.json"
    jobs = tmp_path / "jobs"

    prepared = run_semantic_cli([
        "prepare", str(tmp_path), "--graph", str(graph), "--jobs", str(jobs)
    ])
    assert prepared["protocol"] == "graphify.semantic.v1"
    operation_id = prepared["operation_id"]
    capsys.readouterr()

    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps({
        "nodes": [{"id": "intro", "label": "Intro", "source_file": "docs/intro.md"}],
        "edges": [],
        "hyperedges": [],
    }), encoding="utf-8")
    submitted = run_semantic_cli([
        "submit", "--jobs", str(jobs), "--operation-id", operation_id,
        "--result", str(result_path), "--client", "portable-client", "--model", "local-model",
    ])
    assert submitted["client"]["name"] == "portable-client"
    capsys.readouterr()

    applied = run_semantic_cli([
        "apply", "--jobs", str(jobs), "--operation-id", operation_id, "--graph", str(graph)
    ])
    assert applied["status"] == "applied"
    assert json.loads(graph.read_text(encoding="utf-8"))["nodes"]


def test_semantic_cli_submit_accepts_complete_submission_file(tmp_path: Path):
    from graphify.semantic_cli import run_semantic_cli
    from graphify.semantic_service import prepare_semantic_operation

    source = tmp_path / "note.md"
    source.write_text("portable", encoding="utf-8")
    prep = prepare_semantic_operation(tmp_path, jobs_root=tmp_path / "jobs")
    submission_path = tmp_path / "submission.json"
    submission_path.write_text(json.dumps({
        "operation_id": prep.operation_id,
        "client": {"name": "mcp-client"},
        "model": {"id": "model-x"},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    }), encoding="utf-8")

    submitted = run_semantic_cli([
        "submit", "--jobs", str(tmp_path / "jobs"),
        "--operation-id", prep.operation_id, "--result", str(submission_path),
    ])
    assert submitted["model"]["id"] == "model-x"


def test_extract_without_api_key_defers_semantic_work_instead_of_exiting(tmp_path: Path, monkeypatch, capsys):
    from graphify.__main__ import _run_cli

    (tmp_path / "README.md").write_text("A source for a later client.", encoding="utf-8")
    for name in (
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "MOONSHOT_API_KEY", "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OLLAMA_BASE_URL", "AWS_PROFILE",
        "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ACCESS_KEY_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["graphify", "extract", str(tmp_path), "--no-cluster"])

    try:
        _run_cli()
    except SystemExit as exc:
        assert exc.code == 0

    output = capsys.readouterr().out
    assert "semantic extraction deferred" in output
    jobs = tmp_path / "graphify-out" / "semantic-jobs"
    assert list(jobs.glob("sem-*/request.json"))
    assert (tmp_path / "graphify-out" / "graph.json").is_file()
