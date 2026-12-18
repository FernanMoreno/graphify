"""Provider-neutral preparation for client-executed semantic extraction."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Iterable

from graphify.query_service import GraphQueryService
from graphify.semantic_jobs import SemanticJobStore
from graphify.semantic_protocol import SemanticPreparation, SemanticProtocolError


_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "node_modules",
        "graphify-out",
        ".vault-meta",
        ".raw",
        ".obsidian",
        ".specify",
        ".claude",
        ".codex",
    }
)
_BINARY_SUFFIXES = frozenset(
    {
        ".7z", ".avi", ".bin", ".class", ".dll", ".dmg", ".doc", ".docx",
        ".exe", ".gif", ".ico", ".iso", ".jar", ".jpeg", ".jpg", ".mov",
        ".mp3", ".mp4", ".pdf", ".png", ".so", ".tar", ".webp", ".woff",
        ".woff2", ".xls", ".xlsx", ".zip",
    }
)
_SEMANTIC_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_SEMANTIC_BINARY_SUFFIXES = frozenset({".pdf", *_SEMANTIC_IMAGE_MEDIA_TYPES})
_MAX_INLINE_IMAGE_BYTES = 5 * 1024 * 1024
_DEFAULT_CHUNK_CHARS = 20_000


def _schema() -> dict[str, str]:
    return {"nodes": "array", "edges": "array", "hyperedges": "array"}


def _corpus_files(
    target: Path,
    root: Path,
    excluded: set[Path],
    selected: Iterable[str | Path] | None = None,
) -> list[Path]:
    if selected is not None:
        candidates = [Path(path).resolve() for path in selected]
    elif target.is_file():
        candidates = [target]
    else:
        candidates = []
        for path in target.rglob("*"):
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
                resolved.relative_to(root)
            except (OSError, RuntimeError, ValueError):
                continue
            if any(part in _SKIP_DIRS for part in resolved.relative_to(root).parts):
                continue
            candidates.append(resolved)

    result: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if any(resolved == excluded_path or excluded_path in resolved.parents for excluded_path in excluded):
            continue
        suffix = resolved.suffix.lower()
        if suffix in _BINARY_SUFFIXES and suffix not in _SEMANTIC_BINARY_SUFFIXES:
            continue
        try:
            resolved.relative_to(root)
            # A NUL byte is a reliable indication that this is not a text
            # source. Reject it before handing arbitrary binary to a client.
            if suffix not in _SEMANTIC_BINARY_SUFFIXES and b"\0" in resolved.read_bytes():
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        result.append(resolved)
    return sorted(set(result), key=lambda path: path.as_posix())


def _binary_snapshot(path: Path, inline_limit: int) -> tuple[str, bytes | None]:
    """Hash a binary source while retaining bytes only under ``inline_limit``."""
    digest = hashlib.sha256()
    parts: list[bytes] | None = []
    total = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                total += len(chunk)
                if parts is not None:
                    if total <= inline_limit:
                        parts.append(chunk)
                    else:
                        parts = None
    except OSError as exc:
        raise SemanticProtocolError(f"cannot read semantic source {path}") from exc
    return digest.hexdigest(), b"".join(parts) if parts is not None else None


def _chunk_stem(relative: str) -> str:
    readable = relative.replace("/", "_").replace(".", "_").strip("_") or "source"
    # Keep a readable prefix while encoding the full path to distinguish paths
    # such as ``a/b.png`` and ``a_b.png``.
    encoded = base64.urlsafe_b64encode(relative.encode("utf-8")).decode("ascii").rstrip("=")
    return f"{readable}-{encoded}"


def _chunks_for(path: Path, root: Path, chunk_chars: int):
    from graphify.semantic_protocol import SemanticChunk

    if chunk_chars < 1:
        raise ValueError("chunk_chars must be positive")
    try:
        relative = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()
        source_sha256 = None
        if suffix == ".pdf":
            from graphify.detect import extract_pdf_text

            source_sha256, _ = _binary_snapshot(path, 0)
            text = extract_pdf_text(path)
        elif suffix in _SEMANTIC_IMAGE_MEDIA_TYPES:
            source_sha256, raw = _binary_snapshot(path, _MAX_INLINE_IMAGE_BYTES)
            inline = (
                base64.b64encode(raw).decode("ascii")
                if raw is not None
                else None
            )
            note = f"[image source: {relative}]"
            if inline is None:
                note += " (pixels omitted: file exceeds inline size limit)"
            return [
                SemanticChunk.create(
                    f"{_chunk_stem(relative)}-1",
                    relative,
                    note,
                    media_type=_SEMANTIC_IMAGE_MEDIA_TYPES[suffix],
                    content_base64=inline,
                    source_sha256=source_sha256,
                )
            ]
        else:
            # Keep newline bytes stable across prepare/apply.  ``Path.read_text``
            # uses universal-newline translation, which turns CRLF workspaces into
            # LF chunks; the apply boundary then (correctly) sees the original
            # bytes as a changed source even though the user did not edit it.
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                text = handle.read()
    except (OSError, ValueError) as exc:
        raise SemanticProtocolError(f"cannot read semantic source {path}") from exc
    pieces = [text[index:index + chunk_chars] for index in range(0, len(text), chunk_chars)]
    if not pieces:
        pieces = [""]
    stem = _chunk_stem(relative)
    return [
        SemanticChunk.create(
            f"{stem}-{index + 1}",
            relative,
            piece,
            source_sha256=source_sha256,
        )
        for index, piece in enumerate(pieces)
    ]


def prepare_semantic_operation(
    target: str | Path,
    *,
    graph_path: str | Path | None = None,
    jobs_root: str | Path | None = None,
    root: str | Path | None = None,
    files: Iterable[str | Path] | None = None,
    chunk_chars: int = _DEFAULT_CHUNK_CHARS,
    deep: bool = False,
) -> SemanticPreparation:
    """Create and persist a deterministic extraction request.

    No provider discovery, credentials, network access, or model invocation
    happens here.  The returned request is the complete hand-off for any MCP
    client or local application to execute with its own model.
    """
    target_path = Path(target).resolve()
    if not target_path.exists():
        raise SemanticProtocolError(f"semantic target does not exist: {target}")
    corpus_root = Path(root).resolve() if root is not None else (
        target_path.parent if target_path.is_file() else target_path
    )
    try:
        target_path.relative_to(corpus_root)
    except ValueError as exc:
        raise SemanticProtocolError("semantic target is outside the configured root") from exc
    if not corpus_root.is_dir():
        raise SemanticProtocolError("semantic root must be a directory")

    graph_file = (
        Path(graph_path).resolve()
        if graph_path is not None
        else corpus_root / "graphify-out" / "graph.json"
    )
    if graph_file.exists():
        graph = GraphQueryService.from_path(graph_file)
    else:
        import networkx as nx

        graph = GraphQueryService(nx.MultiDiGraph())

    excluded: set[Path] = {graph_file}
    if jobs_root is not None:
        jobs_path = Path(jobs_root).resolve()
        try:
            jobs_path.relative_to(corpus_root)
        except ValueError:
            pass
        else:
            excluded.add(jobs_path)
    else:
        jobs_path = graph_file.parent / "semantic-jobs"
        excluded.add(jobs_path)

    chunks = [
        chunk
        for path in _corpus_files(target_path, corpus_root, excluded, selected=files)
        for chunk in _chunks_for(path, corpus_root, chunk_chars)
    ]
    # Reuse Graphify's extraction contract as the default instruction set,
    # while keeping the call entirely independent from provider selection.
    from graphify.llm import _extraction_system

    preparation = SemanticPreparation.create(
        graph_fingerprint=graph.graph_fingerprint,
        chunks=chunks,
        schema=_schema(),
        prompt_context=_extraction_system(deep=deep),
    )
    # create() returns what's actually persisted on disk (the existing
    # request when operation_id already exists, otherwise this one) — always
    # return that instead of the locally-built object so a caller never sees
    # a preparation that disagrees with the stored job (BUGS.md B-004).
    return SemanticJobStore(jobs_path).create(preparation)
