"""Optional, provider-neutral embedding indexes for Graphify retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from graphify.paths import load_node_link_graph, write_json_atomic, write_text_atomic
from graphify.semantic_protocol import SemanticProtocolError, legacy_model_slug, model_slug
from graphify.graph_fingerprint import graph_fingerprint


EMBEDDING_PROTOCOL_VERSION = "graphify.embeddings.v1"
_OPERATION_ID_RE = re.compile(r"^emb-[0-9a-f]{24}$")
_GENERATION_RE = re.compile(r"^emb-[0-9a-f]{24}$")
_MAX_DIMENSIONS = 16_384
_MAX_TEXT_CHARS = 8_000


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingItem:
    node_id: str
    text: str
    source_file: str
    content_sha256: str

    @classmethod
    def create(cls, node_id: str, text: str, source_file: str) -> "EmbeddingItem":
        return cls(
            node_id=str(node_id),
            text=str(text),
            source_file=str(source_file),
            content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "node_id": self.node_id,
            "text": self.text,
            "source_file": self.source_file,
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EmbeddingItem":
        try:
            item = cls(
                node_id=str(value["node_id"]),
                text=str(value["text"]),
                source_file=str(value.get("source_file", "")),
                content_sha256=str(value["content_sha256"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticProtocolError("invalid embedding item") from exc
        if not item.node_id or len(item.text) > _MAX_TEXT_CHARS:
            raise SemanticProtocolError("embedding item has invalid id or text size")
        if hashlib.sha256(item.text.encode("utf-8")).hexdigest() != item.content_sha256:
            raise SemanticProtocolError(f"embedding item {item.node_id!r} fingerprint mismatch")
        return item


@dataclass(frozen=True, slots=True)
class EmbeddingPreparation:
    operation_id: str
    graph_fingerprint: str
    source_fingerprint: str
    items: tuple[EmbeddingItem, ...]

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(item.node_id for item in self.items)

    @classmethod
    def create(cls, graph_fingerprint: str, items: Iterable[EmbeddingItem]) -> "EmbeddingPreparation":
        normalized = tuple(sorted(items, key=lambda item: item.node_id))
        ids = [item.node_id for item in normalized]
        if len(ids) != len(set(ids)):
            raise SemanticProtocolError("embedding preparation contains duplicate node ids")
        source_fingerprint = _fingerprint([item.to_dict() for item in normalized])
        operation_id = f"emb-{_fingerprint({'graph': graph_fingerprint, 'source': source_fingerprint})[:24]}"
        return cls(operation_id, graph_fingerprint, source_fingerprint, normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": EMBEDDING_PROTOCOL_VERSION,
            "operation_id": self.operation_id,
            "graph_fingerprint": self.graph_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EmbeddingPreparation":
        if not isinstance(value, dict) or value.get("protocol") != EMBEDDING_PROTOCOL_VERSION:
            raise SemanticProtocolError("unsupported embedding protocol")
        try:
            preparation = cls(
                operation_id=str(value["operation_id"]),
                graph_fingerprint=str(value["graph_fingerprint"]),
                source_fingerprint=str(value["source_fingerprint"]),
                items=tuple(EmbeddingItem.from_dict(item) for item in value["items"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticProtocolError("invalid embedding preparation") from exc
        expected_source = _fingerprint([item.to_dict() for item in preparation.items])
        expected_id = f"emb-{_fingerprint({'graph': preparation.graph_fingerprint, 'source': expected_source})[:24]}"
        if preparation.source_fingerprint != expected_source or preparation.operation_id != expected_id:
            raise SemanticProtocolError("embedding preparation fingerprint mismatch")
        if len(preparation.node_ids) != len(set(preparation.node_ids)):
            raise SemanticProtocolError("embedding preparation contains duplicate node ids")
        return preparation


def _embedding_text(node_id: str, attrs: dict[str, Any]) -> str:
    parts = [str(attrs.get("label") or node_id)]
    for key in ("source_file", "file_type", "rationale", "community_name"):
        value = attrs.get(key)
        if value:
            parts.append(f"{key}: {value}")
    return "\n".join(parts)[:_MAX_TEXT_CHARS]


def prepare_embedding_operation(
    graph_path: str | Path,
    *,
    jobs_root: str | Path | None = None,
    max_text_chars: int = _MAX_TEXT_CHARS,
) -> EmbeddingPreparation:
    graph = load_node_link_graph(graph_path)
    if graph is None:
        raise SemanticProtocolError(f"could not load graph: {graph_path}")
    if max_text_chars < 1 or max_text_chars > _MAX_TEXT_CHARS:
        raise ValueError(f"max_text_chars must be between 1 and {_MAX_TEXT_CHARS}")
    items = [
        EmbeddingItem.create(
            str(node_id),
            _embedding_text(str(node_id), attrs)[:max_text_chars],
            str(attrs.get("source_file") or ""),
        )
        for node_id, attrs in graph.nodes(data=True)
    ]
    preparation = EmbeddingPreparation.create(graph_fingerprint(graph), items)
    root = Path(jobs_root) if jobs_root is not None else Path(graph_path).resolve().parent / "embedding-jobs"
    EmbeddingJobStore(root).create(preparation)
    return preparation


def _validate_vectors(preparation: EmbeddingPreparation, vectors: Any) -> tuple[tuple[str, ...], np.ndarray]:
    if not isinstance(vectors, list) or len(vectors) != len(preparation.items):
        raise SemanticProtocolError("embedding vectors must contain exactly one entry per prepared node")
    by_id: dict[str, list[float]] = {}
    for entry in vectors:
        if not isinstance(entry, dict) or not isinstance(entry.get("node_id"), str):
            raise SemanticProtocolError("embedding vector needs a node_id")
        node_id = entry["node_id"]
        if node_id in by_id:
            raise SemanticProtocolError("embedding vectors contain duplicate node ids")
        raw = entry.get("vector")
        if not isinstance(raw, list) or not raw:
            raise SemanticProtocolError("embedding vector must be a non-empty list")
        values: list[float] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SemanticProtocolError("embedding vector contains a non-numeric value")
            number = float(value)
            if not math.isfinite(number):
                raise SemanticProtocolError("embedding vector contains NaN or infinity")
            values.append(number)
        by_id[node_id] = values
    expected = set(preparation.node_ids)
    if set(by_id) != expected:
        raise SemanticProtocolError("embedding vector ids do not match preparation")
    dimensions = {len(vector) for vector in by_id.values()}
    if len(dimensions) != 1 or not 0 < next(iter(dimensions)) <= _MAX_DIMENSIONS:
        raise SemanticProtocolError("embedding vectors have inconsistent dimensions")
    array = np.asarray([by_id[node_id] for node_id in preparation.node_ids], dtype=np.float32)
    if not np.isfinite(array).all():
        raise SemanticProtocolError("embedding vectors are not finite float32 values")
    return preparation.node_ids, array


def validate_embedding_submission(
    preparation: EmbeddingPreparation,
    submission: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(submission, dict) or submission.get("operation_id") != preparation.operation_id:
        raise SemanticProtocolError("embedding submission operation does not match preparation")
    if not isinstance(submission.get("client"), dict) or not isinstance(submission.get("model"), dict):
        raise SemanticProtocolError("embedding client and model metadata must be objects")
    node_ids, array = _validate_vectors(preparation, submission.get("vectors"))
    model = dict(submission["model"])
    model_id = str(model.get("id") or model.get("name") or "").strip()
    if not model_id:
        raise SemanticProtocolError("embedding model metadata needs id or name")
    normalized_vectors = [
        {"node_id": node_id, "vector": [float(value) for value in array[index].tolist()]}
        for index, node_id in enumerate(node_ids)
    ]
    normalized = {
        "protocol": EMBEDDING_PROTOCOL_VERSION,
        "operation_id": preparation.operation_id,
        "client": dict(submission["client"]),
        "model": model,
        "vectors": normalized_vectors,
        "dimensions": int(array.shape[1]),
        "vectors_fingerprint": _fingerprint(normalized_vectors),
    }
    supplied = submission.get("vectors_fingerprint")
    if supplied is not None and supplied != normalized["vectors_fingerprint"]:
        raise SemanticProtocolError("embedding vectors fingerprint mismatch")
    return normalized


@dataclass(frozen=True, slots=True)
class EmbeddingIndex:
    manifest: dict[str, Any]
    ids: tuple[str, ...]
    vectors: np.ndarray


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, values.astype(np.float32), allow_pickle=False)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _write_index(output_root: Path, preparation: EmbeddingPreparation, submission: dict[str, Any], graph_path: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ids, vectors = _validate_vectors(preparation, submission["vectors"])
    model_id = str(submission["model"].get("id") or submission["model"].get("name"))
    generation = f"emb-{_fingerprint({'operation': preparation.operation_id, 'vectors': submission['vectors_fingerprint']})[:24]}"
    generation_vectors = output_root / f".embeddings.{generation}.npy"
    generation_ids = output_root / f".embeddings.{generation}.ids.json"
    generation_manifest = output_root / f".embeddings.{generation}.manifest.json"
    _write_npy_atomic(generation_vectors, vectors)
    write_json_atomic(generation_ids, list(ids), ensure_ascii=False, indent=2)
    manifest = {
        "protocol": EMBEDDING_PROTOCOL_VERSION,
        "generation": generation,
        "graph_fingerprint": preparation.graph_fingerprint,
        "source_fingerprint": preparation.source_fingerprint,
        "model_id": model_id,
        "dimensions": int(vectors.shape[1]),
        "dtype": "float32",
        "normalization": "none",
        "count": len(ids),
        "node_ids": list(ids),
        "vector_file": generation_vectors.name,
        "ids_file": generation_ids.name,
        "build": {
            "elapsed_ms": 0.0,
            "vector_bytes": int(vectors.nbytes),
        },
    }
    manifest["build"]["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    write_json_atomic(generation_manifest, manifest, ensure_ascii=False, indent=2)
    # The pointer is the commit point. A reader never combines files from two
    # generations, so an interruption before this atomic write leaves the
    # previous valid index selected.
    write_text_atomic(output_root / "embeddings.current", generation + "\n")
    write_json_atomic(output_root / "embeddings.manifest.json", manifest, ensure_ascii=False, indent=2)
    # Stable convenience names are deliberately secondary aliases for tools
    # that inspect the sidecar; loading uses the committed generation pointer.
    _write_npy_atomic(output_root / "embeddings.npy", vectors)
    write_json_atomic(output_root / "embeddings.ids.json", list(ids), ensure_ascii=False, indent=2)
    return manifest


def load_embedding_index(
    output_root: str | Path,
    *,
    graph_path: str | Path | None = None,
    source_fingerprint: str | None = None,
) -> EmbeddingIndex:
    root = Path(output_root).resolve()
    current_path = root / "embeddings.current"
    if current_path.is_file():
        try:
            generation = current_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise SemanticProtocolError("embedding index generation pointer is invalid") from exc
        if not _GENERATION_RE.fullmatch(generation):
            raise SemanticProtocolError("embedding index generation pointer is invalid")
        manifest_path = root / f".embeddings.{generation}.manifest.json"
    else:
        manifest_path = root / "embeddings.manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise SemanticProtocolError("embedding index manifest is missing or invalid") from exc
    if not isinstance(manifest, dict):
        raise SemanticProtocolError("embedding index manifest is missing or invalid")
    if manifest.get("protocol") != EMBEDDING_PROTOCOL_VERSION:
        raise SemanticProtocolError("unsupported embedding index protocol")
    vector_name = manifest.get("vector_file")
    ids_name = manifest.get("ids_file")
    if not isinstance(vector_name, str) or not isinstance(ids_name, str):
        raise SemanticProtocolError("embedding index files are invalid")
    vector_path = (root / vector_name).resolve()
    ids_path = (root / ids_name).resolve()
    try:
        vector_path.relative_to(root)
        ids_path.relative_to(root)
    except ValueError as exc:
        raise SemanticProtocolError("embedding index file escapes output root") from exc
    try:
        vectors = np.load(vector_path, allow_pickle=False)
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, RecursionError, ValueError, json.JSONDecodeError) as exc:
        raise SemanticProtocolError("embedding index payload is invalid") from exc
    vectors = np.asarray(vectors)
    if vectors.dtype != np.float32 or vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise SemanticProtocolError("embedding index vectors must be finite float32 matrix")
    if not isinstance(ids, list) or len(ids) != vectors.shape[0] or len(ids) != manifest.get("count"):
        raise SemanticProtocolError("embedding index vector count does not match ids")
    if not all(isinstance(node_id, str) for node_id in ids) or len(set(ids)) != len(ids):
        raise SemanticProtocolError("embedding index ids are invalid or duplicated")
    if list(ids) != manifest.get("node_ids") or vectors.shape[1] != manifest.get("dimensions"):
        raise SemanticProtocolError("embedding index manifest does not match payload")
    if graph_path is not None:
        graph = load_node_link_graph(graph_path)
        if graph is None:
            raise SemanticProtocolError("embedding index graph is unavailable")
        current_fingerprint = graph_fingerprint(graph)
        if current_fingerprint != manifest.get("graph_fingerprint"):
            raise SemanticProtocolError("embedding index graph fingerprint is stale")
    if source_fingerprint is not None and source_fingerprint != manifest.get("source_fingerprint"):
        raise SemanticProtocolError("embedding index source fingerprint is stale")
    return EmbeddingIndex(manifest, tuple(ids), vectors)


class ClientEmbeddingProvider:
    """Adapter for vectors already generated by an arbitrary client."""

    def __init__(self, vectors: list[list[float]]):
        self.vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if len(texts) != len(self.vectors):
            raise SemanticProtocolError("client embedding count does not match input texts")
        return self.vectors


class EmbeddingProviderError(RuntimeError):
    """Raised when an explicitly selected embedding provider cannot respond."""


class OllamaEmbeddingProvider:
    """Explicit Ollama HTTP adapter; constructing it performs no network call."""

    def __init__(self, base_url: str, model: str, *, timeout: float = 60.0):
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("Ollama embedding base URL must be a non-empty string")
        try:
            parsed = urlsplit(base_url.rstrip("/"))
            hostname = parsed.hostname
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("invalid Ollama embedding base URL") from exc
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or not hostname
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Ollama embedding base URL must be an HTTP(S) origin without query or fragment")
        # Keep the embedding path behind the same metadata/link-local guard as
        # the LLM Ollama adapter.  Embeddings transmit the corpus too.
        from graphify.llm import _validate_ollama_base_url

        _validate_ollama_base_url(base_url, warn=False)
        # OLLAMA_BASE_URL is also used by the OpenAI-compatible chat adapter
        # and commonly ends in /v1.  Ollama's native embedding endpoint lives
        # at /api/embed, so normalize that shared setting without making a
        # second configuration mandatory.
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3].rstrip("/")
        self.base_url = urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment)).rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        url = self.base_url
        if not url.endswith("/api"):
            url += "/api"
        request = urllib.request.Request(
            url + "/embed",
            data=json.dumps({"model": self.model, "input": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise EmbeddingProviderError(f"Ollama embedding request failed: {exc}") from exc
        vectors = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingProviderError("Ollama returned an invalid embedding batch")
        return vectors


class EmbeddingJobStore:
    """Atomic prepare/submit/apply storage for client-generated embeddings."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _job_dir(self, operation_id: str) -> Path:
        if not _OPERATION_ID_RE.fullmatch(operation_id):
            raise SemanticProtocolError("invalid embedding operation id")
        return self.root / operation_id

    def create(self, preparation: EmbeddingPreparation) -> EmbeddingPreparation:
        path = self._job_dir(preparation.operation_id) / "request.json"
        if path.exists():
            return self.load(preparation.operation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, preparation.to_dict(), ensure_ascii=False, indent=2)
        return preparation

    def load(self, operation_id: str) -> EmbeddingPreparation:
        path = self._job_dir(operation_id) / "request.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SemanticProtocolError("embedding operation not found") from exc
        except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("embedding operation record is invalid") from exc
        return EmbeddingPreparation.from_dict(value)

    @staticmethod
    def _model_slug(model_id: str) -> str:
        return model_slug(model_id)

    def _submitted_slugs(self, operation_id: str) -> list[str]:
        job_dir = self._job_dir(operation_id)
        if not job_dir.is_dir():
            return []
        prefix, suffix = "submission.", ".json"
        return sorted(
            p.name[len(prefix):-len(suffix)] for p in job_dir.glob(f"{prefix}*{suffix}")
        )

    def submit(self, submission: dict[str, Any]) -> dict[str, Any]:
        operation_id = submission.get("operation_id") if isinstance(submission, dict) else None
        if not isinstance(operation_id, str):
            raise SemanticProtocolError("embedding submission needs operation_id")
        from graphify.paths import file_lock

        # Serialize the duplicate check with the submission write.  Without
        # this, concurrent clients can both observe a missing model file and
        # the later atomic replace silently discards the earlier vectors.
        with file_lock(self._job_dir(operation_id) / "submissions"):
            return self._submit_locked(submission, operation_id)

    def _submit_locked(
        self, submission: dict[str, Any], operation_id: str
    ) -> dict[str, Any]:
        preparation = self.load(operation_id)
        normalized = validate_embedding_submission(preparation, submission)
        model = normalized["model"]
        model_id = str(model.get("id") or model.get("name") or "")
        slug = self._model_slug(model_id)
        path = self._job_dir(operation_id) / f"submission.{slug}.json"
        legacy_path = self._job_dir(operation_id) / f"submission.{legacy_model_slug(model_id)}.json"
        if not path.exists() and legacy_path.exists():
            path = legacy_path
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
                raise SemanticProtocolError("existing embedding submission is invalid") from exc
            if existing == normalized:
                return existing
            raise SemanticProtocolError("inconsistent duplicate embedding submission")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, normalized, ensure_ascii=False, indent=2)
        return normalized

    def load_submission(self, operation_id: str, *, model: str | None = None) -> dict[str, Any]:
        if model is not None:
            job_dir = self._job_dir(operation_id)
            path = job_dir / f"submission.{self._model_slug(model)}.json"
            legacy_path = job_dir / f"submission.{legacy_model_slug(model)}.json"
            if not path.exists() and legacy_path.exists():
                path = legacy_path
        else:
            slugs = self._submitted_slugs(operation_id)
            if not slugs:
                raise SemanticProtocolError("embedding submission not found")
            if len(slugs) > 1:
                raise SemanticProtocolError(
                    "multiple embedding submissions exist for this operation "
                    f"({', '.join(slugs)}); pass model= to select one"
                )
            path = self._job_dir(operation_id) / f"submission.{slugs[0]}.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SemanticProtocolError("embedding submission not found") from exc
        except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("embedding submission record is invalid") from exc
        preparation = self.load(operation_id)
        return validate_embedding_submission(preparation, value)

    def apply(
        self,
        operation_id: str,
        graph_path: str | Path,
        *,
        output_root: str | Path,
        model: str | None = None,
    ) -> dict[str, Any]:
        submission = self.load_submission(operation_id, model=model)
        preparation = self.load(operation_id)
        resolved_model = str(submission["model"].get("id") or submission["model"].get("name") or "")
        slug = self._model_slug(resolved_model)
        application_path = self._job_dir(operation_id) / f"application.{slug}.json"
        legacy_application_path = self._job_dir(operation_id) / f"application.{legacy_model_slug(resolved_model)}.json"
        if not application_path.exists() and legacy_application_path.exists():
            application_path = legacy_application_path
        resolved_output_root = Path(output_root).resolve()
        if application_path.exists():
            try:
                value = json.loads(application_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
                raise SemanticProtocolError("embedding application record is invalid") from exc
            if not isinstance(value, dict):
                raise SemanticProtocolError("embedding application record is invalid")
            expected_generation = f"emb-{_fingerprint({'operation': preparation.operation_id, 'vectors': submission['vectors_fingerprint']})[:24]}"
            if (
                value.get("index_root") == str(resolved_output_root)
                and value.get("operation_id") == operation_id
                and value.get("model_id") == resolved_model
            ):
                try:
                    index = load_embedding_index(
                        resolved_output_root,
                        graph_path=graph_path,
                        source_fingerprint=preparation.source_fingerprint,
                    )
                except SemanticProtocolError:
                    pass
                else:
                    if index.manifest.get("generation") == expected_generation:
                        return value
        current = load_node_link_graph(graph_path)
        if current is None or graph_fingerprint(current) != preparation.graph_fingerprint:
            raise SemanticProtocolError("stale embedding operation: graph changed after preparation")
        manifest = _write_index(resolved_output_root, preparation, submission, Path(graph_path))
        applied = {
            "protocol": EMBEDDING_PROTOCOL_VERSION,
            "operation_id": operation_id,
            "status": "applied",
            "index_root": str(resolved_output_root),
            "graph_fingerprint": preparation.graph_fingerprint,
            "source_fingerprint": preparation.source_fingerprint,
            "model_id": manifest["model_id"],
        }
        write_json_atomic(application_path, applied, ensure_ascii=False, indent=2)
        return applied
