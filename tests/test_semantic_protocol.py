"""Tests for the client-neutral semantic extraction protocol."""

from __future__ import annotations

import pytest


def _preparation():
    from graphify.semantic_protocol import SemanticPreparation

    return SemanticPreparation.create(
        graph_fingerprint="graph-1",
        chunks=[
            {"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"},
        ],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )


def test_preparation_round_trips_with_client_neutral_metadata():
    preparation = _preparation()
    restored = preparation.from_dict(preparation.to_dict())

    assert restored.operation_id == preparation.operation_id
    assert restored.graph_fingerprint == "graph-1"
    assert restored.allowed_sources == ("docs/intro.md",)


def test_submission_accepts_any_client_model_metadata():
    from graphify.semantic_protocol import validate_submission

    preparation = _preparation()
    result = {
        "nodes": [{"id": "intro", "label": "Introduction", "source_file": "docs/intro.md"}],
        "edges": [],
        "hyperedges": [],
    }
    validated = validate_submission(
        preparation,
        {
            "operation_id": preparation.operation_id,
            "client": {"name": "arbitrary-client", "version": "1"},
            "model": {"provider": "unknown", "id": "local-model"},
            "result": result,
        },
    )

    assert validated["result"] == result
    assert validated["client"]["name"] == "arbitrary-client"


def test_submission_rejects_source_outside_preparation_scope():
    from graphify.semantic_protocol import SemanticProtocolError, validate_submission

    preparation = _preparation()
    with pytest.raises(SemanticProtocolError, match="outside"):
        validate_submission(
            preparation,
            {
                "operation_id": preparation.operation_id,
                "client": {"name": "any"},
                "model": {"id": "any"},
                "result": {
                    "nodes": [{"id": "secret", "source_file": "private.md"}],
                    "edges": [],
                    "hyperedges": [],
                },
            },
        )


def test_submission_rejects_result_item_without_source_file():
    from graphify.semantic_protocol import SemanticProtocolError, validate_submission

    preparation = _preparation()
    with pytest.raises(SemanticProtocolError, match="source_file"):
        validate_submission(
            preparation,
            {
                "operation_id": preparation.operation_id,
                "client": {"name": "any"},
                "model": {"id": "any"},
                "result": {
                    "nodes": [{"id": "unscoped"}],
                    "edges": [],
                    "hyperedges": [],
                },
            },
        )


def test_model_slug_preserves_identity_for_path_like_model_ids():
    import hashlib

    from graphify.semantic_protocol import model_slug

    assert model_slug("org/model") != model_slug("org_model")
    assert model_slug("a/b") != model_slug("a_b")
    assert model_slug("a/b") != model_slug(
        f"a_b-{hashlib.sha256(b'a/b').hexdigest()[:12]}"
    )


def test_operation_id_changes_with_schema_or_prompt_context():
    """BUGS.md B-004: operation_id used to be computed only from
    graph_fingerprint + source_fingerprint, so a deep-mode prepare (same
    graph, same chunks, different prompt) collided with a prior non-deep
    prepare's operation_id and silently reused its persisted request."""
    from graphify.semantic_protocol import SemanticPreparation

    base = _preparation()
    same_contract = SemanticPreparation.create(
        graph_fingerprint="graph-1",
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Extract entities and relations.",
    )
    different_prompt = SemanticPreparation.create(
        graph_fingerprint="graph-1",
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array"},
        prompt_context="Deep extraction with more rigor.",
    )
    different_schema = SemanticPreparation.create(
        graph_fingerprint="graph-1",
        chunks=[{"chunk_id": "chunk-1", "source_file": "docs/intro.md", "text": "Intro"}],
        schema={"nodes": "array", "edges": "array", "hyperedges": "array", "extra": "array"},
        prompt_context="Extract entities and relations.",
    )

    assert same_contract.operation_id == base.operation_id
    assert different_prompt.operation_id != base.operation_id
    assert different_schema.operation_id != base.operation_id
    # from_dict must accept its own round trip.
    assert (
        SemanticPreparation.from_dict(different_prompt.to_dict()).operation_id
        == different_prompt.operation_id
    )


def test_submission_rejects_stale_operation():
    from graphify.semantic_protocol import SemanticProtocolError, validate_submission

    preparation = _preparation()
    with pytest.raises(SemanticProtocolError, match="operation"):
        validate_submission(
            preparation,
            {
                "operation_id": "other-operation",
                "client": {},
                "model": {},
                "result": {"nodes": [], "edges": [], "hyperedges": []},
            },
        )


def test_submission_rejects_recursion_error_as_protocol_error(monkeypatch):
    import graphify.semantic_protocol as protocol
    from graphify.semantic_protocol import SemanticProtocolError, validate_submission

    result = {
        "nodes": [{"id": "intro", "source_file": "docs/intro.md"}],
        "edges": [],
        "hyperedges": [],
    }
    preparation = _preparation()
    monkeypatch.setattr(
        protocol,
        "_canonical",
        lambda _value: (_ for _ in ()).throw(RecursionError("nested result")),
    )

    with pytest.raises(SemanticProtocolError, match="JSON serializable"):
        validate_submission(
            preparation,
            {
                "operation_id": preparation.operation_id,
                "client": {},
                "model": {},
                "result": result,
            },
        )
