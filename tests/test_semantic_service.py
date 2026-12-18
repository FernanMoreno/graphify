"""Tests for provider-neutral semantic operation preparation."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


def test_prepare_collects_bounded_source_chunks_without_calling_a_provider(tmp_path: Path, monkeypatch):
    from graphify.semantic_service import prepare_semantic_operation

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "intro.md").write_text("# Intro\nGraphify is local-first.", encoding="utf-8")
    (tmp_path / "docs" / "notes.txt").write_text("A second source.", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "ignored.md").write_text("must not escape the corpus", encoding="utf-8")
    graph_path = tmp_path / "graphify-out" / "graph.json"
    graph_path.parent.mkdir()
    graph_path.write_text(
        json.dumps(json_graph.node_link_data(nx.MultiDiGraph(), edges="links")),
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    preparation = prepare_semantic_operation(
        tmp_path,
        graph_path=graph_path,
        jobs_root=tmp_path / "jobs",
    )

    assert preparation.allowed_sources == ("docs/intro.md", "docs/notes.txt")
    assert "graphify semantic extraction agent" in preparation.prompt_context
    assert (tmp_path / "jobs" / preparation.operation_id / "request.json").is_file()


def test_prepare_is_client_neutral_and_reusable(tmp_path: Path):
    from graphify.semantic_service import prepare_semantic_operation

    source = tmp_path / "README.md"
    source.write_text("A portable source.", encoding="utf-8")
    first = prepare_semantic_operation(tmp_path, jobs_root=tmp_path / "jobs")
    second = prepare_semantic_operation(tmp_path, jobs_root=tmp_path / "jobs")

    assert first.to_dict() == second.to_dict()
    assert "client" not in first.to_dict()
    assert "model" not in first.to_dict()


def test_prepare_rejects_target_outside_explicit_root(tmp_path: Path):
    import pytest

    from graphify.semantic_service import prepare_semantic_operation
    from graphify.semantic_protocol import SemanticProtocolError

    outside = tmp_path.parent / "outside-semantic.md"
    outside.write_text("outside", encoding="utf-8")
    with pytest.raises(SemanticProtocolError, match="root"):
        prepare_semantic_operation(outside, root=tmp_path)


def test_prepare_deep_and_default_get_distinct_operations_with_correct_prompts(tmp_path: Path):
    """BUGS.md B-004: preparing the same corpus with deep=False then
    deep=True used to collide on operation_id (identity ignored schema/
    prompt_context), so the deep prepare's returned object showed the new
    deep prompt but the job actually persisted on disk under that id kept
    the earlier non-deep prompt."""
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_service import prepare_semantic_operation

    source = tmp_path / "README.md"
    source.write_text("A portable source.", encoding="utf-8")
    jobs = tmp_path / "jobs"

    shallow = prepare_semantic_operation(tmp_path, jobs_root=jobs, deep=False)
    deep = prepare_semantic_operation(tmp_path, jobs_root=jobs, deep=True)

    assert shallow.operation_id != deep.operation_id
    store = SemanticJobStore(jobs)
    assert store.load(deep.operation_id).prompt_context == deep.prompt_context
    assert store.load(shallow.operation_id).prompt_context == shallow.prompt_context


def test_prepare_apply_accepts_crlf_sources_without_false_stale_rejection(tmp_path: Path):
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_service import prepare_semantic_operation

    source = tmp_path / "docs" / "windows.md"
    source.parent.mkdir()
    source.write_bytes(b"# Windows document\r\n\r\nCRLF content.\r\n")
    graph = tmp_path / "graphify-out" / "graph.json"
    graph.parent.mkdir()
    graph.write_text(
        json.dumps(json_graph.node_link_data(nx.MultiDiGraph(), edges="links")),
        encoding="utf-8",
    )
    jobs = tmp_path / "jobs"

    preparation = prepare_semantic_operation(
        source, graph_path=graph, jobs_root=jobs, root=tmp_path
    )
    store = SemanticJobStore(jobs)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {"name": "host-agent"},
        "model": {"id": "local-model"},
        "result": {
            "nodes": [{
                "id": "windows_doc",
                "label": "Windows document",
                "source_file": "docs/windows.md",
            }],
            "edges": [],
            "hyperedges": [],
        },
    })

    applied = store.apply(preparation.operation_id, graph, root=tmp_path)

    assert applied["status"] == "applied"
    assert any(
        attrs.get("source_file") == "docs/windows.md"
        for _, attrs in GraphQueryService.from_path(graph).graph.nodes(data=True)
    )


def test_prepare_keeps_papers_and_images_in_the_client_neutral_job(tmp_path: Path):
    from graphify.semantic_service import prepare_semantic_operation

    (tmp_path / "guide.md").write_text("Guide", encoding="utf-8")
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.7 not a full document")
    (tmp_path / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00pixels")

    preparation = prepare_semantic_operation(
        tmp_path, jobs_root=tmp_path / "jobs", root=tmp_path
    )

    assert set(preparation.allowed_sources) == {"diagram.png", "guide.md", "paper.pdf"}
    image = next(chunk for chunk in preparation.chunks if chunk.source_file == "diagram.png")
    assert image.media_type == "image/png"
    assert image.content_base64


def test_prepare_apply_accepts_binary_semantic_sources(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_service import prepare_semantic_operation

    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.7 not a full document")
    (tmp_path / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00pixels")
    graph = tmp_path / "graphify-out" / "graph.json"
    graph.parent.mkdir()
    graph.write_text(
        json.dumps(json_graph.node_link_data(nx.MultiDiGraph(), edges="links")),
        encoding="utf-8",
    )
    jobs = tmp_path / "jobs"
    preparation = prepare_semantic_operation(
        tmp_path, graph_path=graph, jobs_root=jobs, root=tmp_path
    )
    store = SemanticJobStore(jobs)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {"name": "host-agent"},
        "model": {"id": "local-model"},
        "result": {
            "nodes": [
                {"id": "paper", "label": "Paper", "source_file": "paper.pdf"},
                {"id": "diagram", "label": "Diagram", "source_file": "diagram.png"},
            ],
            "edges": [],
            "hyperedges": [],
        },
    })

    applied = store.apply(preparation.operation_id, graph, root=tmp_path)

    assert applied["status"] == "applied"


def test_prepare_streams_oversized_images_without_loading_them_whole(tmp_path: Path, monkeypatch):
    from graphify.semantic_service import prepare_semantic_operation

    image = tmp_path / "large.png"
    image.write_bytes(b"x" * (5 * 1024 * 1024 + 1))
    original_read_bytes = Path.read_bytes

    def fail_if_called(self):
        if self == image:
            raise AssertionError("oversized images must be read in bounded chunks")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_if_called)
    preparation = prepare_semantic_operation(tmp_path, jobs_root=tmp_path / "jobs")

    chunk = preparation.chunks[0]
    assert chunk.source_file == "large.png"
    assert chunk.content_base64 is None


def test_prepare_gives_distinct_chunk_ids_to_colliding_path_stems(tmp_path: Path):
    from graphify.semantic_service import prepare_semantic_operation

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.png").write_bytes(b"first")
    (tmp_path / "a_b.png").write_bytes(b"second")

    preparation = prepare_semantic_operation(tmp_path, jobs_root=tmp_path / "jobs")

    chunks = [chunk for chunk in preparation.chunks if chunk.source_file.endswith(".png")]
    assert len(chunks) == 2
    assert len({chunk.chunk_id for chunk in chunks}) == 2
