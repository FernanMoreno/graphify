"""Context shared by extractor orchestration and implementations."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator


_SCAN_ROOT: ContextVar[Path | None] = ContextVar("graphify_scan_root", default=None)


def active_scan_root() -> Path | None:
    """Return the scan root for the extraction currently in progress."""
    return _SCAN_ROOT.get()


@contextmanager
def scan_root(root: Path) -> Iterator[None]:
    """Make *root* available to extractors without importing the orchestrator."""
    token = _SCAN_ROOT.set(root.resolve())
    try:
        yield
    finally:
        _SCAN_ROOT.reset(token)
