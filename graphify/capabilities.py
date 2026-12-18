"""Provider-neutral capability description for CLI and MCP discovery."""

from __future__ import annotations


def capabilities() -> dict:
    """Describe available paths without probing networks or reading secrets."""
    return {
        "protocol": "graphify.capabilities.v1",
        "structural": {
            "available": True,
            "api_key_required": False,
            "network_required": False,
            "description": "Local AST graph extraction and graph queries",
        },
        "semantic": {
            "client_executed": {
                "available": True,
                "api_key_required": False,
                "network_required": False,
                "description": "Prepare/submit/apply with any host client or model",
            },
            "server_executed": {
                "available": True,
                "explicit_selection_required": True,
                "description": "Optional configured backend adapters",
            },
        },
        "embeddings": {
            "client_executed": True,
            "sidecar_index": True,
            "mandatory": False,
            "server_adapters": ["ollama"],
            "description": "Validated optional index; never built implicitly",
        },
        "retrieval": {
            "strategies": ["auto", "graph", "lexical", "graph+lexical", "embedding", "hybrid"],
            "default": "auto",
            "fallback": "graph+lexical",
        },
    }
