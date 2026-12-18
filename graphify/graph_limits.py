"""Low-level resource limits shared by graph readers.

This module intentionally has no dependency on path routing or security
policy.  Callers that need a security-specific compatibility wrapper can
provide the effective cap explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_GRAPH_FILE_BYTES = 512 * 1024 * 1024


def max_graph_file_bytes(default: int = DEFAULT_GRAPH_FILE_BYTES) -> int:
    """Resolve ``GRAPHIFY_MAX_GRAPH_BYTES`` using *default* as fallback."""
    raw = os.environ.get("GRAPHIFY_MAX_GRAPH_BYTES", "").strip()
    if not raw:
        return default
    text = raw.upper()
    multiplier = 1
    if text.endswith("GB"):
        multiplier = 1024 * 1024 * 1024
        text = text[:-2].strip()
    elif text.endswith("MB"):
        multiplier = 1024 * 1024
        text = text[:-2].strip()
    try:
        value = int(text)
    except ValueError:
        return default
    if value <= 0:
        return default
    return value * multiplier


def enforce_graph_file_size_cap(path: Path, *, cap: int | None = None) -> None:
    """Reject *path* before parsing when it exceeds the graph byte cap."""
    path = Path(path)
    effective_cap = max_graph_file_bytes() if cap is None else cap
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size > effective_cap:
        raise ValueError(
            f"graph file {path} is {size:_d} bytes, exceeds {effective_cap:_d}-byte cap\n"
            f"(set GRAPHIFY_MAX_GRAPH_BYTES=<bytes> or "
            f"GRAPHIFY_MAX_GRAPH_BYTES=<N>GB to raise the limit)"
        )
