"""Tests for the optional, validated embedding sidecar."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from networkx.readwrite import json_graph


def _graph(tmp_path: Path) -> Path:
    graph_path = tmp_path / "graph.json"
    graph = nx.DiGraph()
    graph.add_node("a", label="Authentication", source_file="auth.md")
    graph.add_node("b", label="Database", source_file="db.md")
    graph.add_edge("a", "b", relation="uses")
    graph_path.write_text(
        json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8"
    )
    return graph_path


def test_client_embedding_round_trip_writes_and_loads_valid_sidecar(tmp_path: Path):
    from graphify.embeddings import (
        EmbeddingJobStore,
        load_embedding_index,
        prepare_embedding_operation,
    )

    graph = _graph(tmp_path)
    jobs = tmp_path / "embedding-jobs"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    store.submit({
        "operation_id": prep.operation_id,
        "client": {"name": "generic-mcp-client"},
        "model": {"id": "local-anything"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })
    applied = store.apply(prep.operation_id, graph, output_root=tmp_path / "retrieval")
    loaded = load_embedding_index(tmp_path / "retrieval", graph_path=graph)

    assert applied["status"] == "applied"
    assert loaded.manifest["model_id"] == "local-anything"
    assert loaded.ids == ("a", "b")
    assert loaded.vectors.shape == (2, 2)
    assert np.allclose(loaded.vectors[0], [1.0, 0.0])


def test_embedding_store_rejects_invalid_utf8_request_record(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore
    from graphify.semantic_protocol import SemanticProtocolError

    operation_id = "emb-" + "a" * 24
    request = tmp_path / "jobs" / operation_id / "request.json"
    request.parent.mkdir(parents=True)
    request.write_bytes(b"\xff")

    with pytest.raises(SemanticProtocolError, match="operation record"):
        EmbeddingJobStore(tmp_path / "jobs").load(operation_id)


def test_embedding_validation_rejects_nan_wrong_dimension_and_duplicate_ids(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation
    from graphify.semantic_protocol import SemanticProtocolError

    graph = _graph(tmp_path)
    prep = prepare_embedding_operation(graph, jobs_root=tmp_path / "jobs")
    store = EmbeddingJobStore(tmp_path / "jobs")
    for vectors in (
        [{"node_id": "a", "vector": [float("nan")]}, {"node_id": "b", "vector": [1.0]}],
        [{"node_id": "a", "vector": [1.0, 0.0]}, {"node_id": "a", "vector": [0.0, 1.0]}],
    ):
        with pytest.raises(SemanticProtocolError):
            store.submit({
                "operation_id": prep.operation_id,
                "client": {},
                "model": {"id": "m"},
                "vectors": vectors,
            })


def test_embedding_apply_rejects_stale_graph_and_preserves_previous_index(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation
    from graphify.semantic_protocol import SemanticProtocolError

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    output = tmp_path / "retrieval"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    store.submit({
        "operation_id": prep.operation_id,
        "client": {}, "model": {"id": "m"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })
    output.mkdir()
    sentinel = b"previous-valid-index"
    (output / "embeddings.npy").write_bytes(sentinel)
    graph.write_text(graph.read_text(encoding="utf-8").replace("Database", "Changed"), encoding="utf-8")
    with pytest.raises(SemanticProtocolError, match="stale"):
        store.apply(prep.operation_id, graph, output_root=output)
    assert (output / "embeddings.npy").read_bytes() == sentinel


def test_embedding_store_accepts_a_second_model_for_the_same_operation(tmp_path: Path):
    """BUGS.md B-005: submitting vectors from a second model for the SAME
    operation_id used to be rejected as an "inconsistent duplicate
    embedding submission" — the whole content-derived operation identity
    is correctly model-independent, but submission/application storage was
    keyed by operation_id alone, so a second model had nowhere to go."""
    from graphify.embeddings import (
        EmbeddingJobStore,
        load_embedding_index,
        prepare_embedding_operation,
    )
    from graphify.semantic_protocol import SemanticProtocolError

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)

    for model_id, vectors in (
        ("model-a", [[1.0, 0.0], [0.0, 1.0]]),
        ("model-b", [[0.5, 0.5], [0.5, -0.5]]),
    ):
        store.submit({
            "operation_id": prep.operation_id,
            "client": {"name": "generic-mcp-client"},
            "model": {"id": model_id},
            "vectors": [
                {"node_id": "a", "vector": vectors[0]},
                {"node_id": "b", "vector": vectors[1]},
            ],
        })

    output_a = tmp_path / "retrieval-a"
    output_b = tmp_path / "retrieval-b"
    applied_a = store.apply(prep.operation_id, graph, output_root=output_a, model="model-a")
    applied_b = store.apply(prep.operation_id, graph, output_root=output_b, model="model-b")

    assert applied_a["status"] == applied_b["status"] == "applied"
    assert applied_a["model_id"] == "model-a"
    assert applied_b["model_id"] == "model-b"
    loaded_a = load_embedding_index(output_a, graph_path=graph)
    loaded_b = load_embedding_index(output_b, graph_path=graph)
    assert loaded_a.manifest["model_id"] == "model-a"
    assert loaded_b.manifest["model_id"] == "model-b"

    with pytest.raises(SemanticProtocolError, match="multiple"):
        store.apply(prep.operation_id, graph, output_root=tmp_path / "retrieval-ambiguous")


def test_embedding_submit_race_keeps_inconsistent_duplicate_rejected(tmp_path: Path, monkeypatch):
    import graphify.embeddings as embeddings_module
    from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation
    from graphify.semantic_protocol import SemanticProtocolError, model_slug

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    submissions = [
        {
            "operation_id": prep.operation_id,
            "client": {"name": "client-a"},
            "model": {"id": "same-model"},
            "vectors": [
                {"node_id": "a", "vector": [1.0, 0.0]},
                {"node_id": "b", "vector": [0.0, 1.0]},
            ],
        },
        {
            "operation_id": prep.operation_id,
            "client": {"name": "client-b"},
            "model": {"id": "same-model"},
            "vectors": [
                {"node_id": "a", "vector": [0.5, 0.5]},
                {"node_id": "b", "vector": [0.5, -0.5]},
            ],
        },
    ]
    original_write = embeddings_module.write_json_atomic
    first_paused = threading.Event()
    release_first = threading.Event()
    second_reached_write = threading.Event()
    first_submission_write = True
    state_lock = threading.Lock()

    def delayed_write(path, *args, **kwargs):
        nonlocal first_submission_write
        if path.name == f"submission.{model_slug('same-model')}.json":
            with state_lock:
                is_first = first_submission_write
                first_submission_write = False
            if is_first:
                first_paused.set()
                assert release_first.wait(timeout=5)
            else:
                second_reached_write.set()
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(embeddings_module, "write_json_atomic", delayed_write)
    results: list[object] = []

    def submit(value):
        try:
            results.append(store.submit(value))
        except Exception as exc:  # noqa: BLE001 - assert the race outcome below
            results.append(exc)

    first = threading.Thread(target=submit, args=(submissions[0],))
    second = threading.Thread(target=submit, args=(submissions[1],))
    first.start()
    assert first_paused.wait(timeout=5)
    second.start()
    second_reached_write.wait(timeout=0.5)
    release_first.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert len(results) == 2
    assert sum(isinstance(result, SemanticProtocolError) for result in results) == 1


def test_embedding_apply_writes_a_second_explicit_output_root(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore, load_embedding_index, prepare_embedding_operation

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    store.submit({
        "operation_id": prep.operation_id,
        "client": {},
        "model": {"id": "same-model"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })

    first_root = tmp_path / "retrieval-a"
    second_root = tmp_path / "retrieval-b"
    store.apply(prep.operation_id, graph, output_root=first_root)
    second = store.apply(prep.operation_id, graph, output_root=second_root)

    assert second["index_root"] == str(second_root.resolve())
    assert load_embedding_index(second_root, graph_path=graph).manifest["model_id"] == "same-model"


def test_embedding_apply_rebuilds_when_marked_index_is_broken(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore, load_embedding_index, prepare_embedding_operation

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    output = tmp_path / "retrieval"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    store.submit({
        "operation_id": prep.operation_id,
        "client": {},
        "model": {"id": "same-model"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })
    store.apply(prep.operation_id, graph, output_root=output)
    index = load_embedding_index(output, graph_path=graph)
    (output / index.manifest["vector_file"]).unlink()

    store.apply(prep.operation_id, graph, output_root=output)

    assert load_embedding_index(output, graph_path=graph).vectors.shape == (2, 2)


def test_load_embedding_index_rejects_non_object_manifest(tmp_path: Path):
    from graphify.embeddings import load_embedding_index
    from graphify.semantic_protocol import SemanticProtocolError

    output = tmp_path / "retrieval"
    output.mkdir()
    (output / "embeddings.manifest.json").write_text("[]", encoding="utf-8")

    with pytest.raises(SemanticProtocolError, match="manifest"):
        load_embedding_index(output)


def test_embedding_store_reads_legacy_v1_submission_slug(tmp_path: Path):
    from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation
    from graphify.semantic_protocol import model_slug

    graph = _graph(tmp_path)
    jobs = tmp_path / "jobs"
    prep = prepare_embedding_operation(graph, jobs_root=jobs)
    store = EmbeddingJobStore(jobs)
    normalized = store.submit({
        "operation_id": prep.operation_id,
        "client": {},
        "model": {"id": "org/model"},
        "vectors": [
            {"node_id": "a", "vector": [1.0, 0.0]},
            {"node_id": "b", "vector": [0.0, 1.0]},
        ],
    })
    new_path = jobs / prep.operation_id / f"submission.{model_slug('org/model')}.json"
    legacy_path = jobs / prep.operation_id / "submission.org_model.json"
    new_path.rename(legacy_path)

    assert store.load_submission(prep.operation_id, model="org/model") == normalized


def test_ollama_provider_is_explicit_and_uses_provider_boundary(monkeypatch):
    from graphify.embeddings import OllamaEmbeddingProvider

    called = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"embeddings": [[0.25, 0.75]]}).encode()

    def fake_urlopen(request, timeout):
        called["url"] = request.full_url
        called["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaEmbeddingProvider("http://127.0.0.1:11434", "nomic-embed-text", timeout=3)
    assert provider.embed(["hello"]) == [[0.25, 0.75]]
    assert called["url"].endswith("/api/embed")
    assert called["timeout"] == 3


def test_ollama_provider_accepts_shared_openai_compatible_base_url(monkeypatch):
    from graphify.embeddings import OllamaEmbeddingProvider

    called = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"embeddings": [[1.0]]}'

    def fake_urlopen(request, timeout):
        called["url"] = request.full_url
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    OllamaEmbeddingProvider("http://127.0.0.1:11434/v1", "nomic").embed(["hello"])
    assert called["url"] == "http://127.0.0.1:11434/api/embed"


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://127.0.0.1:11434",
    "127.0.0.1:11434",
    "http://127.0.0.1:11434?token=secret",
])
def test_ollama_embedding_provider_rejects_invalid_endpoint_urls(url):
    from graphify.embeddings import OllamaEmbeddingProvider

    with pytest.raises(ValueError):
        OllamaEmbeddingProvider(url, "nomic")


def test_ollama_embedding_provider_blocks_metadata_endpoint():
    from graphify.embeddings import OllamaEmbeddingProvider

    with pytest.raises(ValueError):
        OllamaEmbeddingProvider("http://169.254.169.254:11434", "nomic")
