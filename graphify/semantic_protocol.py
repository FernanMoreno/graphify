"""Versioned, provider-neutral protocol for client-executed extraction."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any


PROTOCOL_VERSION = "graphify.semantic.v1"
MAX_RESULT_BYTES = 10 * 1024 * 1024
MAX_INLINE_CHUNK_BYTES = 5 * 1024 * 1024
_ENCODED_MODEL_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+-[0-9a-f]{12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SemanticProtocolError(ValueError):
    """Raised when a semantic operation crosses its declared boundary."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def model_slug(model_id: str) -> str:
    """Filesystem-safe key identifying a model within one job/operation.

    A preparation's identity is content-only (graph + source text/nodes to
    process), deliberately independent of which model will process it — the
    same preparation is reusable across models. Submissions and applied
    results DO depend on the model, so ``SemanticJobStore`` and
    ``EmbeddingJobStore`` namespace those files by this slug instead of one
    fixed filename per operation_id, otherwise a second model's submission
    collides with the first's as an "inconsistent duplicate" (BUGS.md B-005,
    and the same shape in ``SemanticJobStore.submit()``).
    """
    raw = str(model_id)
    slug = legacy_model_slug(raw)
    # Sanitising alone is not injective: common IDs such as `org/model` and
    # `org_model` would address the same submission file. Preserve the readable
    # slug for already-safe IDs, and add a stable suffix whenever the spelling
    # had to change (including empty/ punctuation-only IDs).
    if slug != raw or _ENCODED_MODEL_SLUG_RE.fullmatch(raw):
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        slug = f"{slug}-{digest}"
    return slug


def legacy_model_slug(model_id: str) -> str:
    """Return the pre-v1.1 slug used by already-persisted job files."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_id)).strip("_.") or "model"


@dataclass(frozen=True, slots=True)
class SemanticChunk:
    chunk_id: str
    source_file: str
    text: str
    content_sha256: str
    media_type: str | None = None
    content_base64: str | None = None
    source_sha256: str | None = None

    @classmethod
    def create(
        cls,
        chunk_id: str,
        source_file: str,
        text: str,
        *,
        media_type: str | None = None,
        content_base64: str | None = None,
        source_sha256: str | None = None,
    ) -> "SemanticChunk":
        chunk = cls(
            chunk_id=chunk_id,
            source_file=source_file,
            text=text,
            content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            media_type=media_type,
            content_base64=content_base64,
            source_sha256=source_sha256,
        )
        chunk._validate_inline_content()
        return chunk

    def _validate_inline_content(self) -> None:
        if self.media_type is not None and (
            not isinstance(self.media_type, str) or not self.media_type.strip()
        ):
            raise SemanticProtocolError("semantic chunk media_type must be a non-empty string")
        if self.content_base64 is None:
            decoded = None
        else:
            if self.media_type is None:
                raise SemanticProtocolError("inline semantic chunk content needs media_type")
            if not isinstance(self.content_base64, str):
                raise SemanticProtocolError("semantic chunk content_base64 must be a string")
            try:
                decoded = base64.b64decode(self.content_base64, validate=True)
            except (ValueError, TypeError) as exc:
                raise SemanticProtocolError("semantic chunk content_base64 is invalid") from exc
            if len(decoded) > MAX_INLINE_CHUNK_BYTES:
                raise SemanticProtocolError("semantic chunk inline content exceeds size limit")
        if self.source_sha256 is not None and (
            not isinstance(self.source_sha256, str)
            or _SHA256_RE.fullmatch(self.source_sha256) is None
        ):
            raise SemanticProtocolError("semantic chunk source_sha256 is invalid")

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "text": self.text,
            "content_sha256": self.content_sha256,
        }
        if self.media_type is not None:
            value["media_type"] = self.media_type
        if self.content_base64 is not None:
            value["content_base64"] = self.content_base64
        if self.source_sha256 is not None:
            value["source_sha256"] = self.source_sha256
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SemanticChunk":
        try:
            chunk = cls(
                chunk_id=str(value["chunk_id"]),
                source_file=str(value["source_file"]),
                text=str(value["text"]),
                content_sha256=str(value["content_sha256"]),
                media_type=value.get("media_type"),
                content_base64=value.get("content_base64"),
                source_sha256=value.get("source_sha256"),
            )
        except (KeyError, TypeError) as exc:
            raise SemanticProtocolError("invalid semantic chunk") from exc
        expected = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        if chunk.content_sha256 != expected:
            raise SemanticProtocolError(f"chunk {chunk.chunk_id!r} content fingerprint mismatch")
        if not chunk.chunk_id or not chunk.source_file:
            raise SemanticProtocolError("semantic chunks need chunk_id and source_file")
        chunk._validate_inline_content()
        return chunk


@dataclass(frozen=True, slots=True)
class SemanticPreparation:
    operation_id: str
    graph_fingerprint: str
    source_fingerprint: str
    chunks: tuple[SemanticChunk, ...]
    schema: dict[str, Any]
    prompt_context: str

    @property
    def allowed_sources(self) -> tuple[str, ...]:
        return tuple(sorted({chunk.source_file for chunk in self.chunks}))

    @classmethod
    def create(
        cls,
        *,
        graph_fingerprint: str,
        chunks: list[dict[str, Any]] | tuple[SemanticChunk, ...],
        schema: dict[str, Any],
        prompt_context: str,
    ) -> "SemanticPreparation":
        normalized = tuple(
            chunk if isinstance(chunk, SemanticChunk) else SemanticChunk.create(
                str(chunk["chunk_id"]),
                str(chunk["source_file"]),
                str(chunk["text"]),
                media_type=chunk.get("media_type"),
                content_base64=chunk.get("content_base64"),
                source_sha256=chunk.get("source_sha256"),
            )
            for chunk in chunks
        )
        source_fingerprint = _fingerprint([chunk.to_dict() for chunk in normalized])
        # The operation id must be sensitive to everything that changes the
        # extraction contract, not just the graph/source it runs over.
        # Otherwise two preparations with the same graph+chunks but a
        # different schema or prompt (e.g. --deep vs default) collide on the
        # same operation_id, and the second prepare() silently reuses the
        # first one's persisted request instead of its own (BUGS.md B-004).
        contract_fingerprint = _fingerprint({"schema": dict(schema), "prompt_context": str(prompt_context)})
        operation_id = f"sem-{_fingerprint({'graph': graph_fingerprint, 'source': source_fingerprint, 'contract': contract_fingerprint})[:24]}"
        return cls(
            operation_id=operation_id,
            graph_fingerprint=graph_fingerprint,
            source_fingerprint=source_fingerprint,
            chunks=normalized,
            schema=dict(schema),
            prompt_context=str(prompt_context),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "operation_id": self.operation_id,
            "graph_fingerprint": self.graph_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "allowed_sources": list(self.allowed_sources),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "schema": self.schema,
            "prompt_context": self.prompt_context,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SemanticPreparation":
        if not isinstance(value, dict) or value.get("protocol") != PROTOCOL_VERSION:
            raise SemanticProtocolError("unsupported semantic protocol")
        try:
            chunks = tuple(SemanticChunk.from_dict(item) for item in value["chunks"])
            preparation = cls(
                operation_id=str(value["operation_id"]),
                graph_fingerprint=str(value["graph_fingerprint"]),
                source_fingerprint=str(value["source_fingerprint"]),
                chunks=chunks,
                schema=dict(value["schema"]),
                prompt_context=str(value["prompt_context"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticProtocolError("invalid semantic preparation") from exc
        if preparation.source_fingerprint != _fingerprint([chunk.to_dict() for chunk in chunks]):
            raise SemanticProtocolError("preparation source fingerprint mismatch")
        contract_fingerprint = _fingerprint(
            {"schema": preparation.schema, "prompt_context": preparation.prompt_context}
        )
        expected_id = f"sem-{_fingerprint({'graph': preparation.graph_fingerprint, 'source': preparation.source_fingerprint, 'contract': contract_fingerprint})[:24]}"
        if preparation.operation_id != expected_id:
            raise SemanticProtocolError("preparation operation fingerprint mismatch")
        if tuple(value.get("allowed_sources", ())) != preparation.allowed_sources:
            raise SemanticProtocolError("preparation source scope mismatch")
        return preparation


def validate_submission(preparation: SemanticPreparation, submission: dict[str, Any]) -> dict[str, Any]:
    """Validate a model result without requiring knowledge of its provider."""
    if not isinstance(submission, dict):
        raise SemanticProtocolError("semantic submission must be an object")
    if submission.get("operation_id") != preparation.operation_id:
        raise SemanticProtocolError("semantic submission operation does not match preparation")
    if not isinstance(submission.get("client"), dict) or not isinstance(submission.get("model"), dict):
        raise SemanticProtocolError("client and model metadata must be objects")
    result = submission.get("result")
    if not isinstance(result, dict):
        raise SemanticProtocolError("semantic result must be an object")
    for key in ("nodes", "edges", "hyperedges"):
        if not isinstance(result.get(key), list):
            raise SemanticProtocolError(f"semantic result field {key!r} must be a list")
        if not all(isinstance(item, dict) for item in result[key]):
            raise SemanticProtocolError(f"semantic result field {key!r} contains a non-object")
    allowed = set(preparation.allowed_sources)
    for key in ("nodes", "edges", "hyperedges"):
        for item in result[key]:
            source_file = item.get("source_file")
            if not isinstance(source_file, str) or not source_file:
                raise SemanticProtocolError(
                    f"semantic result item in {key!r} needs source_file"
                )
            if source_file not in allowed:
                raise SemanticProtocolError(
                    f"semantic result source {source_file!r} is outside preparation scope"
                )
    try:
        encoded = _canonical(result).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise SemanticProtocolError("semantic result is not JSON serializable") from exc
    if len(encoded) > MAX_RESULT_BYTES:
        raise SemanticProtocolError("semantic result exceeds size limit")
    normalized = {
        "protocol": PROTOCOL_VERSION,
        "operation_id": preparation.operation_id,
        "client": dict(submission["client"]),
        "model": dict(submission["model"]),
        "result": result,
        "result_fingerprint": _fingerprint(result),
    }
    supplied = submission.get("result_fingerprint")
    if supplied is not None and supplied != normalized["result_fingerprint"]:
        raise SemanticProtocolError("semantic result fingerprint mismatch")
    return normalized
