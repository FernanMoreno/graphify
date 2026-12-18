"""Tests for durable semantic extraction operations."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import networkx as nx
from networkx.readwrite import json_graph

from tests.test_semantic_protocol import _preparation


def test_job_store_round_trips_preparation_atomically(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)

    restored = store.load(preparation.operation_id)
    assert restored.to_dict() == preparation.to_dict()
    assert (tmp_path / preparation.operation_id / "request.json").is_file()


def test_job_store_accepts_and_deduplicates_valid_submission(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)
    submission = {
        "operation_id": preparation.operation_id,
        "client": {"name": "any-client"},
        "model": {"id": "any-model"},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    }

    first = store.submit(submission)
    second = store.submit(submission)
    assert first == second


def test_job_store_rejects_malformed_application_state_records(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticProtocolError

    store = SemanticJobStore(tmp_path)
    application = tmp_path / "application.json"
    application.write_text("{}", encoding="utf-8")
    journal = tmp_path / "journal.json"
    journal.write_text(json.dumps({"operation_id": "sem-abc"}), encoding="utf-8")

    with pytest.raises(SemanticProtocolError, match="application record"):
        store._read_application_record(application)
    with pytest.raises(SemanticProtocolError, match="journal"):
        store._read_journal(journal, "sem-abc")


def test_job_store_rejects_inconsistent_duplicate_submission(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticProtocolError

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)
    submission = {
        "operation_id": preparation.operation_id,
        "client": {"name": "any-client"},
        "model": {"id": "any-model"},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    }
    store.submit(submission)
    changed = dict(submission)
    changed["result"] = {
        "nodes": [{"id": "different", "source_file": "docs/intro.md"}],
        "edges": [],
        "hyperedges": [],
    }
    with pytest.raises(SemanticProtocolError, match="duplicate"):
        store.submit(changed)


def test_job_store_submit_race_keeps_inconsistent_duplicate_rejected(tmp_path: Path, monkeypatch):
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticProtocolError, model_slug

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)
    submissions = [
        {
            "operation_id": preparation.operation_id,
            "client": {"name": "client-a"},
            "model": {"id": "same-model"},
            "result": {
                "nodes": [{"id": "a", "source_file": "docs/intro.md"}],
                "edges": [],
                "hyperedges": [],
            },
        },
        {
            "operation_id": preparation.operation_id,
            "client": {"name": "client-b"},
            "model": {"id": "same-model"},
            "result": {
                "nodes": [{"id": "b", "source_file": "docs/intro.md"}],
                "edges": [],
                "hyperedges": [],
            },
        },
    ]
    original_write = __import__("graphify.semantic_jobs", fromlist=["write_json_atomic"]).write_json_atomic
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

    monkeypatch.setattr("graphify.semantic_jobs.write_json_atomic", delayed_write)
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


def test_job_store_revalidates_persisted_submission_before_loading(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticProtocolError

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {"name": "any-client"},
        "model": {"id": "any-model"},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    })
    path = tmp_path / preparation.operation_id / "submission.any-model.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["result"]["nodes"] = [{"id": "unscoped"}]
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(SemanticProtocolError, match="source_file"):
        store.load_submission(preparation.operation_id, model="any-model")


def test_job_store_reads_legacy_v1_submission_slug(tmp_path: Path):
    from graphify.semantic_jobs import SemanticJobStore

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    store.create(preparation)
    submission = {
        "operation_id": preparation.operation_id,
        "client": {"name": "any-client"},
        "model": {"id": "org/model"},
        "result": {
            "nodes": [{"id": "intro", "source_file": "docs/intro.md"}],
            "edges": [],
            "hyperedges": [],
        },
    }
    from graphify.semantic_protocol import validate_submission

    normalized = validate_submission(preparation, submission)
    path = tmp_path / preparation.operation_id / "submission.org_model.json"
    path.write_text(json.dumps(normalized), encoding="utf-8")

    assert store.load_submission(preparation.operation_id, model="org/model") == normalized


def test_job_store_does_not_leave_partial_json_on_failed_write(tmp_path: Path, monkeypatch):
    from graphify.semantic_jobs import SemanticJobStore

    preparation = _preparation()
    store = SemanticJobStore(tmp_path)
    original = json.dump

    def fail_once(*args, **kwargs):
        raise OSError("simulated interruption")

    monkeypatch.setattr(json, "dump", fail_once)
    with pytest.raises(OSError):
        store.create(preparation)
    assert not list(tmp_path.rglob("*.tmp"))
    monkeypatch.setattr(json, "dump", original)


def test_job_store_applies_client_result_and_is_idempotent(tmp_path: Path):
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation

    graph_path = tmp_path / "graph.json"
    empty = nx.MultiDiGraph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    submission = {
        "operation_id": preparation.operation_id,
        "client": {"name": "any-client"},
        "model": {"id": "any-model"},
        "result": {
            "nodes": [{"id": "intro", "label": "Introduction", "source_file": "docs/intro.md"}],
            "edges": [],
            "hyperedges": [],
        },
    }
    store.submit(submission)

    first = store.apply(preparation.operation_id, graph_path)
    second = store.apply(preparation.operation_id, graph_path)
    assert first == second
    # The existing builder canonicalizes semantic ids from their source path.
    assert GraphQueryService.from_path(graph_path).graph.has_node("docs_intro")


def test_job_store_refuses_stale_graph_apply(tmp_path: Path):
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation, SemanticProtocolError

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps({"directed": True, "nodes": [{"id": "changed"}], "links": []}),
        encoding="utf-8",
    )
    empty = nx.MultiDiGraph()
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {},
        "model": {},
        "result": {"nodes": [], "edges": [], "hyperedges": []},
    })
    with pytest.raises(SemanticProtocolError, match="stale"):
        store.apply(preparation.operation_id, graph_path)


def test_job_store_accepts_a_second_model_for_the_same_operation(tmp_path: Path):
    """Same shape as BUGS.md B-005, but in SemanticJobStore: two different
    models submitting a result for the SAME operation_id used to collide as
    an "inconsistent duplicate semantic submission" — the content-derived
    operation identity is correctly model-independent, so submissions must
    be namespaced by model instead of one fixed filename per operation."""
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation, SemanticProtocolError

    graph_path = tmp_path / "graph.json"
    empty = nx.MultiDiGraph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)

    for model_id, node_id in (("model-a", "intro_a"), ("model-b", "intro_b")):
        store.submit({
            "operation_id": preparation.operation_id,
            "client": {"name": "any-client"},
            "model": {"id": model_id},
            "result": {
                "nodes": [{"id": node_id, "label": "Introduction", "source_file": "docs/intro.md"}],
                "edges": [],
                "hyperedges": [],
            },
        })

    with pytest.raises(SemanticProtocolError, match="multiple"):
        store.load_submission(preparation.operation_id)

    graph_a = tmp_path / "graph-a.json"
    graph_a.write_text(graph_path.read_text(encoding="utf-8"), encoding="utf-8")
    graph_b = tmp_path / "graph-b.json"
    graph_b.write_text(graph_path.read_text(encoding="utf-8"), encoding="utf-8")

    applied_a = store.apply(preparation.operation_id, graph_a, model="model-a")
    applied_b = store.apply(preparation.operation_id, graph_b, model="model-b")

    assert applied_a["status"] == applied_b["status"] == "applied"
    assert GraphQueryService.from_path(graph_a).graph.has_node("docs_intro_a")
    assert GraphQueryService.from_path(graph_b).graph.has_node("docs_intro_b")


def test_job_store_apply_recovers_from_crash_after_graph_write(tmp_path: Path, monkeypatch):
    """BUGS.md B-003: a crash between the graph.json write and the
    application.json marker used to make the operation permanently
    unrecoverable — the retry's fingerprint check saw the graph this same
    operation had already changed and raised "stale operation" forever."""
    import graphify.semantic_jobs as semantic_jobs_mod
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation

    graph_path = tmp_path / "graph.json"
    empty = nx.MultiDiGraph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {}, "model": {},
        "result": {
            "nodes": [{"id": "intro", "label": "Introduction", "source_file": "docs/intro.md"}],
            "edges": [],
            "hyperedges": [],
        },
    })

    real_write = semantic_jobs_mod.write_json_atomic

    def _crash_before_marker(path, obj, **kwargs):
        name = Path(path).name
        if name.startswith("application.") and not name.startswith("application.pending."):
            raise OSError("simulated crash before application marker")
        return real_write(path, obj, **kwargs)

    monkeypatch.setattr(semantic_jobs_mod, "write_json_atomic", _crash_before_marker)
    with pytest.raises(OSError, match="simulated crash"):
        store.apply(preparation.operation_id, graph_path)
    # graph.json changed but the final application marker never landed
    # (the write-ahead journal, application.pending.*.json, legitimately does).
    job_dir = tmp_path / "jobs" / preparation.operation_id
    assert not [
        p for p in job_dir.glob("application.*.json")
        if not p.name.startswith("application.pending.")
    ]
    assert GraphQueryService.from_path(graph_path).graph.has_node("docs_intro")

    monkeypatch.setattr(semantic_jobs_mod, "write_json_atomic", real_write)
    applied = store.apply(preparation.operation_id, graph_path)

    assert applied["status"] == "applied"
    assert GraphQueryService.from_path(graph_path).graph.has_node("docs_intro")


def test_job_store_does_not_reuse_application_marker_for_another_graph(tmp_path: Path):
    """An applied marker belongs to its graph path, not just its operation ID."""
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation, SemanticProtocolError

    empty = nx.MultiDiGraph()
    graph_a = tmp_path / "graph-a.json"
    graph_a.write_text(
        json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8"
    )
    other = nx.MultiDiGraph()
    other.add_node("existing", label="Existing", source_file="existing.py")
    graph_b = tmp_path / "graph-b.json"
    graph_b.write_text(
        json.dumps(json_graph.node_link_data(other, edges="links")), encoding="utf-8"
    )

    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {},
        "model": {},
        "result": {
            "nodes": [{"id": "intro", "source_file": "docs/intro.md"}],
            "edges": [],
            "hyperedges": [],
        },
    })

    store.apply(preparation.operation_id, graph_a)

    with pytest.raises(SemanticProtocolError, match="different graph"):
        store.apply(preparation.operation_id, graph_b)


def test_job_store_apply_lock_serializes_concurrent_applies_to_same_graph(tmp_path: Path, monkeypatch):
    """BUGS.md B-002: two prepared operations against the SAME base graph,
    applied concurrently, used to both pass the staleness check before
    either wrote graph.json — the second write silently discarded the
    first while both apply() calls reported status "applied". The critical
    section must be serialized so whichever runs second sees the first
    one's write and is loudly rejected as stale instead of clobbering it."""
    import threading
    import time

    import graphify.build as build_mod
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation, SemanticProtocolError

    graph_path = tmp_path / "graph.json"
    empty = nx.MultiDiGraph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    base_fingerprint = GraphQueryService(empty).graph_fingerprint

    def _prep(name: str) -> SemanticPreparation:
        return SemanticPreparation.create(
            graph_fingerprint=base_fingerprint,
            chunks=[{"chunk_id": "chunk-1", "source_file": f"docs/{name}.md", "text": name}],
            schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
            prompt_context="Extract entities and relations.",
        )

    prep_a, prep_b = _prep("alpha"), _prep("beta")
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(prep_a)
    store.create(prep_b)
    store.submit({
        "operation_id": prep_a.operation_id, "client": {}, "model": {},
        "result": {"nodes": [{"id": "alpha", "source_file": "docs/alpha.md"}], "edges": [], "hyperedges": []},
    })
    store.submit({
        "operation_id": prep_b.operation_id, "client": {}, "model": {},
        "result": {"nodes": [{"id": "beta", "source_file": "docs/beta.md"}], "edges": [], "hyperedges": []},
    })

    real_load = build_mod._load_existing_graph
    release = threading.Event()
    calls = {"n": 0}

    def _delayed_load(graph_path_arg):
        calls["n"] += 1
        loaded = real_load(graph_path_arg)
        if calls["n"] == 1:
            # Hold the FIRST caller's already-completed read open long enough
            # for a concurrent second apply() to run its own full
            # read-merge-write cycle. Without a lock around apply(), the
            # first caller then resumes with this stale pre-race snapshot
            # and overwrites the second caller's write.
            release.wait(timeout=2)
        return loaded

    monkeypatch.setattr(build_mod, "_load_existing_graph", _delayed_load)

    results: dict[str, object] = {}

    def _apply(name: str, operation_id: str) -> None:
        try:
            results[name] = store.apply(operation_id, graph_path)
        except SemanticProtocolError as exc:
            results[name] = exc

    t1 = threading.Thread(target=_apply, args=("a", prep_a.operation_id))
    t2 = threading.Thread(target=_apply, args=("b", prep_b.operation_id))
    t1.start()
    time.sleep(0.1)  # let t1 reach _load_existing_graph and block on release
    t2.start()
    time.sleep(0.2)  # give t2 a chance to race in if apply() isn't locked
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    outcomes = list(results.values())
    applied = [o for o in outcomes if isinstance(o, dict) and o.get("status") == "applied"]
    stale = [o for o in outcomes if isinstance(o, SemanticProtocolError)]
    assert len(applied) == 1, results
    assert len(stale) == 1, results
    assert "stale" in str(stale[0])
    # The winner's node must be present and nothing was silently dropped:
    # exactly one node, never zero, never both-claimed-success-one-missing.
    assert GraphQueryService.from_path(graph_path).graph.number_of_nodes() == 1


def test_job_store_apply_preserves_an_undirected_graphs_directedness(tmp_path: Path):
    """Composition bug: GraphQueryService.from_path forces directed=True
    internally to preserve edge-arc order (matching graphify/serve.py's
    #2309/#2487 fix), stashing the real value in
    graph.graph["_logical_directed"]. apply() used to read
    current.graph.is_directed() directly, always seeing True, and fed that
    into build_merge(directed=True) - silently and permanently flipping an
    undirected graph.json (graphify's normal output shape) to directed on
    the very first semantic apply."""
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation

    graph_path = tmp_path / "graph.json"
    empty = nx.Graph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService.from_path(graph_path).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {}, "model": {},
        "result": {
            "nodes": [{"id": "intro", "label": "Introduction", "source_file": "docs/intro.md"}],
            "edges": [], "hyperedges": [],
        },
    })

    store.apply(preparation.operation_id, graph_path)

    on_disk = json.loads(graph_path.read_text(encoding="utf-8"))
    assert on_disk["directed"] is False


def test_job_store_apply_recovers_from_crash_on_an_undirected_graph(tmp_path: Path, monkeypatch):
    """Same crash-recovery shape as
    test_job_store_apply_recovers_from_crash_after_graph_write, but against
    an undirected graph.json (graphify's normal output). Composition bug:
    once current_directed correctly preserves the real (False)
    directedness, build_merge's `merged` is genuinely undirected and
    graph_fingerprint(merged) hashes it honestly (directed: false). The
    retry's current.graph_fingerprint, read via GraphQueryService.from_path,
    forces directed=True internally - unless graph_fingerprint() also
    consults _logical_directed, that mismatch makes a legitimate
    crash-recovery permanently look like a stale operation."""
    import graphify.semantic_jobs as semantic_jobs_mod
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation

    graph_path = tmp_path / "graph.json"
    empty = nx.Graph()
    graph_path.write_text(json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8")
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService.from_path(graph_path).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {}, "model": {},
        "result": {
            "nodes": [{"id": "intro", "label": "Introduction", "source_file": "docs/intro.md"}],
            "edges": [], "hyperedges": [],
        },
    })

    real_write = semantic_jobs_mod.write_json_atomic

    def _crash_before_marker(path, obj, **kwargs):
        name = Path(path).name
        if name.startswith("application.") and not name.startswith("application.pending."):
            raise OSError("simulated crash before application marker")
        return real_write(path, obj, **kwargs)

    monkeypatch.setattr(semantic_jobs_mod, "write_json_atomic", _crash_before_marker)
    with pytest.raises(OSError, match="simulated crash"):
        store.apply(preparation.operation_id, graph_path)

    monkeypatch.setattr(semantic_jobs_mod, "write_json_atomic", real_write)
    applied = store.apply(preparation.operation_id, graph_path)

    assert applied["status"] == "applied"
    assert GraphQueryService.from_path(graph_path).graph.has_node("docs_intro")
    assert json.loads(graph_path.read_text(encoding="utf-8"))["directed"] is False


def test_job_store_apply_updates_semantic_cache_and_manifest(tmp_path: Path):
    from graphify.query_service import GraphQueryService
    from graphify.semantic_jobs import SemanticJobStore
    from graphify.semantic_protocol import SemanticPreparation

    source = tmp_path / "note.md"
    source.write_text("Intro", encoding="utf-8")
    graph_path = tmp_path / "graphify-out" / "graph.json"
    graph_path.parent.mkdir()
    empty = nx.MultiDiGraph()
    graph_path.write_text(
        json.dumps(json_graph.node_link_data(empty, edges="links")), encoding="utf-8"
    )
    preparation = SemanticPreparation.create(
        graph_fingerprint=GraphQueryService(empty).graph_fingerprint,
        chunks=[{"chunk_id": "chunk-1", "source_file": "note.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    store = SemanticJobStore(tmp_path / "jobs")
    store.create(preparation)
    store.submit({
        "operation_id": preparation.operation_id,
        "client": {},
        "model": {},
        "result": {
            "nodes": [{"id": "intro", "label": "Introduction", "source_file": "note.md"}],
            "edges": [],
            "hyperedges": [],
        },
    })

    applied = store.apply(preparation.operation_id, graph_path, root=tmp_path)

    assert applied["status"] == "applied"
    assert applied["state_sync"]["cache"]["status"] == "updated"
    assert applied["state_sync"]["manifest"]["status"] == "updated"
    manifest = json.loads((graph_path.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["note.md"]["semantic_hash"]
    assert list((graph_path.parent / "cache" / "semantic").rglob("*.json"))
