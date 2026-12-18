"""Tests for embedding CLI JSON boundaries."""

from __future__ import annotations

import json
from pathlib import Path


def test_embedding_cli_client_round_trip(tmp_path: Path, capsys):
    from graphify.embedding_cli import run_embedding_cli
    from tests.test_embeddings import _graph

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    output = tmp_path / "retrieval"
    preparation = run_embedding_cli(["prepare", str(graph), "--jobs", str(jobs)])
    capsys.readouterr()
    vectors = tmp_path / "vectors.json"
    vectors.write_text(json.dumps([
        {"node_id": "a", "vector": [1.0, 0.0]},
        {"node_id": "b", "vector": [0.0, 1.0]},
    ]), encoding="utf-8")
    run_embedding_cli([
        "submit", "--jobs", str(jobs), "--operation-id", preparation["operation_id"],
        "--vectors", str(vectors), "--model", "client-model",
    ])
    capsys.readouterr()
    applied = run_embedding_cli([
        "apply", "--jobs", str(jobs), "--operation-id", preparation["operation_id"],
        "--graph", str(graph), "--output", str(output),
    ])
    assert applied["status"] == "applied"
    assert (output / "embeddings.manifest.json").is_file()


def test_embedding_cli_build_rejects_unknown_provider(tmp_path: Path):
    import pytest

    from graphify.embedding_cli import run_embedding_cli
    from tests.test_embeddings import _graph

    with pytest.raises(SystemExit):
        run_embedding_cli(["build", str(_graph(tmp_path)), "--provider", "unknown"])


def test_embedding_cli_rejects_invalid_utf8_json(tmp_path: Path):
    from graphify.embedding_cli import _read_json

    path = tmp_path / "vectors.json"
    path.write_bytes(b"\xff")

    import pytest

    with pytest.raises(ValueError, match="invalid JSON"):
        _read_json(path)
