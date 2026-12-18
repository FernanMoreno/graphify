"""Tests for provider-neutral capability discovery."""

from graphify.capabilities import capabilities


def test_capabilities_are_keyless_and_client_neutral():
    value = capabilities()

    assert value["structural"]["api_key_required"] is False
    assert value["semantic"]["client_executed"]["available"] is True
    assert value["embeddings"]["mandatory"] is False
    assert "claude" not in str(value["semantic"]["client_executed"]).lower()
