"""Atomic storage for provider-neutral semantic operations."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from graphify.paths import GRAPHIFY_OUT, write_json_atomic
from graphify.semantic_protocol import (
    SemanticPreparation,
    SemanticProtocolError,
    legacy_model_slug,
    model_slug,
    validate_submission,
)


_OPERATION_ID_RE = re.compile(r"^sem-[0-9a-f]{24}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise SemanticProtocolError(f"cannot read semantic source: {path}") from exc
    return digest.hexdigest()


class SemanticJobStore:
    """Persist preparation/submission records under one controlled directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _job_dir(self, operation_id: str) -> Path:
        if not _OPERATION_ID_RE.fullmatch(operation_id):
            raise SemanticProtocolError("invalid semantic operation id")
        return self.root / operation_id

    def create(self, preparation: SemanticPreparation) -> SemanticPreparation:
        path = self._job_dir(preparation.operation_id) / "request.json"
        if path.exists():
            return self.load(preparation.operation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, preparation.to_dict(), ensure_ascii=False, indent=2)
        return preparation

    def load(self, operation_id: str) -> SemanticPreparation:
        path = self._job_dir(operation_id) / "request.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SemanticProtocolError("semantic operation not found") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("semantic operation record is invalid") from exc
        return SemanticPreparation.from_dict(value)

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
            raise SemanticProtocolError("semantic submission needs operation_id")
        from graphify.paths import file_lock

        # The duplicate check and both artifact writes must be one critical
        # section.  Otherwise two different results for the same model can
        # both observe a missing file and the later atomic replace silently
        # discards the earlier submission.
        with file_lock(self._job_dir(operation_id) / "submissions"):
            return self._submit_locked(submission, operation_id)

    def _submit_locked(
        self, submission: dict[str, Any], operation_id: str
    ) -> dict[str, Any]:
        preparation = self.load(operation_id)
        normalized = validate_submission(preparation, submission)
        model = normalized["model"]
        model_id = str(model.get("id") or model.get("name") or "")
        slug = model_slug(model_id)
        job_dir = self._job_dir(operation_id)
        path = job_dir / f"submission.{slug}.json"
        legacy_path = job_dir / f"submission.{legacy_model_slug(model_id)}.json"
        if not path.exists() and legacy_path.exists():
            path = legacy_path
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SemanticProtocolError("existing semantic submission is invalid") from exc
            if existing == normalized:
                return existing
            raise SemanticProtocolError("inconsistent duplicate semantic submission")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, normalized, ensure_ascii=False, indent=2)
        # Keep the extracted payload as a conventional, provider-neutral
        # artifact as well as inside submission.<model>.json.  Clients that
        # stream or archive the result can inspect this file without
        # knowing the submission envelope, while the envelope remains the
        # source of truth for idempotency and metadata.
        stored_slug = path.name[len("submission."):-len(".json")]
        write_json_atomic(
            job_dir / f"result.{stored_slug}.json",
            normalized["result"],
            ensure_ascii=False,
            indent=2,
        )
        return normalized

    def load_submission(self, operation_id: str, *, model: str | None = None) -> dict[str, Any]:
        if model is not None:
            job_dir = self._job_dir(operation_id)
            path = job_dir / f"submission.{model_slug(model)}.json"
            legacy_path = job_dir / f"submission.{legacy_model_slug(model)}.json"
            if not path.exists() and legacy_path.exists():
                path = legacy_path
        else:
            slugs = self._submitted_slugs(operation_id)
            if not slugs:
                raise SemanticProtocolError("semantic submission not found")
            if len(slugs) > 1:
                raise SemanticProtocolError(
                    "multiple semantic submissions exist for this operation "
                    f"({', '.join(slugs)}); pass model= to select one"
                )
            path = self._job_dir(operation_id) / f"submission.{slugs[0]}.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SemanticProtocolError("semantic submission not found") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("semantic submission record is invalid") from exc
        preparation = self.load(operation_id)
        return validate_submission(preparation, value)

    def _read_application_record(self, path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("semantic application record is invalid") from exc
        if not isinstance(value, dict) or value.get("status") != "applied":
            raise SemanticProtocolError("semantic application record is invalid")
        return value

    def _reuse_application_record(
        self, path: Path, operation_id: str, graph_path: Path
    ) -> dict[str, Any]:
        """Return a marker only when it still describes the requested graph."""
        value = self._read_application_record(path)
        if value.get("operation_id") != operation_id:
            raise SemanticProtocolError("semantic application record belongs to another operation")
        stored_graph = value.get("graph_path")
        if not isinstance(stored_graph, str) or not stored_graph:
            raise SemanticProtocolError("semantic application record has no graph path")
        try:
            same_graph = Path(stored_graph).resolve() == graph_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise SemanticProtocolError("could not verify semantic application graph") from exc
        if not same_graph:
            raise SemanticProtocolError("semantic application record belongs to a different graph")
        stored_fingerprint = value.get("graph_fingerprint")
        if not isinstance(stored_fingerprint, str) or not stored_fingerprint:
            raise SemanticProtocolError("semantic application record has no graph fingerprint")
        try:
            from graphify.query_service import GraphQueryService

            current_fingerprint = GraphQueryService.from_path(graph_path).graph_fingerprint
        except Exception as exc:
            raise SemanticProtocolError("could not verify semantic application graph") from exc
        if current_fingerprint != stored_fingerprint:
            raise SemanticProtocolError("semantic application graph changed after apply")
        return value

    def _read_journal(self, path: Path, operation_id: str) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SemanticProtocolError("semantic application journal is invalid") from exc
        if (
            not isinstance(value, dict)
            or value.get("operation_id") != operation_id
            or not isinstance(value.get("expected_pre_fingerprint"), str)
            or not isinstance(value.get("expected_post_fingerprint"), str)
            or not value["expected_pre_fingerprint"]
            or not value["expected_post_fingerprint"]
        ):
            raise SemanticProtocolError("semantic application journal is invalid")
        return value

    def apply(
        self,
        operation_id: str,
        graph_path: str | Path,
        *,
        root: str | Path | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Apply one validated client result to the graph exactly once.

        The preparation records the graph fingerprint the client saw.  We
        re-read that graph immediately before merging so a result produced
        against an older graph cannot silently overwrite newer work.  The
        application marker is written last and makes retries idempotent.

        More than one model can submit a result for the same operation_id
        (BUGS.md B-005 shape); ``model`` selects which submission to apply,
        auto-selecting when exactly one has been submitted.

        The whole read-check-merge-write section is serialized with a
        process-exclusive lock scoped to ``graph_path``: without it, two
        concurrent applies against the same graph can both pass the
        staleness check before either writes, and the second write silently
        discards the first (BUGS.md B-002).

        A write-ahead journal (``application.pending.<model>.json``) records
        the graph fingerprint this operation expects to produce *before*
        graph.json is written, so a crash between that write and the final
        ``application.<model>.json`` marker is recoverable on retry instead
        of looking like a stale operation caused by someone else's change
        (BUGS.md B-003).
        """
        from graphify.paths import file_lock

        submission = self.load_submission(operation_id, model=model)
        graph_file = Path(graph_path)
        resolved_model = submission["model"]
        slug = model_slug(str(resolved_model.get("id") or resolved_model.get("name") or ""))
        job_dir = self._job_dir(operation_id)
        application_path = job_dir / f"application.{slug}.json"
        journal_path = job_dir / f"application.pending.{slug}.json"
        legacy_slug = legacy_model_slug(str(resolved_model.get("id") or resolved_model.get("name") or ""))
        legacy_application_path = job_dir / f"application.{legacy_slug}.json"
        legacy_journal_path = job_dir / f"application.pending.{legacy_slug}.json"
        if not application_path.exists() and legacy_application_path.exists():
            application_path = legacy_application_path
        if not journal_path.exists() and legacy_journal_path.exists():
            journal_path = legacy_journal_path
        if application_path.exists():
            return self._reuse_application_record(application_path, operation_id, graph_file)

        with file_lock(graph_file):
            # Re-check now that the lock is held: another process may have
            # finished applying this exact operation while this one waited.
            if application_path.exists():
                return self._reuse_application_record(application_path, operation_id, graph_file)

            preparation = self.load(operation_id)
            result = submission.get("result")
            if not isinstance(result, dict):
                raise SemanticProtocolError("semantic submission result is invalid")

            from graphify.query_service import GraphQueryService

            if graph_file.exists():
                current = GraphQueryService.from_path(graph_file)
                # from_path always forces the loaded graph directed=True
                # internally (arc-order preservation, #2309/#2487); the
                # graph's real directedness is stashed in
                # _logical_directed. Reading is_directed() here directly
                # would always see True and permanently flip an undirected
                # graph.json to directed on the very first semantic apply.
                current_directed = current.graph.graph.get(
                    "_logical_directed", current.graph.is_directed()
                )
            else:
                import networkx as nx

                current = GraphQueryService(nx.MultiDiGraph())
                current_directed = True

            journal = self._read_journal(journal_path, operation_id)
            resume_from_committed_graph = False
            if journal is not None:
                if current.graph_fingerprint == journal["expected_post_fingerprint"]:
                    # graph.json was already written by a prior attempt that
                    # crashed before the application marker; do not re-merge.
                    resume_from_committed_graph = True
                elif current.graph_fingerprint != journal["expected_pre_fingerprint"]:
                    raise SemanticProtocolError(
                        "stale semantic operation: graph changed after preparation"
                    )
                # else: the pre-fingerprint still matches, so the previous
                # attempt crashed before writing graph.json - fall through
                # and redo the merge+write below.
            elif current.graph_fingerprint != preparation.graph_fingerprint:
                raise SemanticProtocolError(
                    "stale semantic operation: graph changed after preparation"
                )

            # Check source bytes when the caller supplies the scan root.  This is
            # intentionally optional for clients that submit self-contained
            # chunks; the graph fingerprint remains mandatory in either case.
            if root is not None:
                from collections import defaultdict

                source_root = Path(root).resolve()
                expected_sources: dict[str, list[Any]] = defaultdict(list)
                for chunk in preparation.chunks:
                    expected_sources[chunk.source_file].append(chunk)
                for source_file, chunks in expected_sources.items():
                    source = (source_root / source_file).resolve()
                    try:
                        source.relative_to(source_root)
                    except ValueError as exc:
                        raise SemanticProtocolError(
                            f"semantic source is outside root: {source_file}"
                        ) from exc
                    if not source.is_file():
                        raise SemanticProtocolError(
                            f"stale semantic operation: source unavailable: {source_file}"
                        )
                    expected_hashes = {chunk.source_sha256 for chunk in chunks if chunk.source_sha256}
                    if len(expected_hashes) > 1:
                        raise SemanticProtocolError(
                            f"invalid semantic preparation: inconsistent source hash: {source_file}"
                        )
                    if expected_hashes:
                        if _sha256_file(source) != next(iter(expected_hashes)):
                            raise SemanticProtocolError(
                                f"stale semantic operation: source changed: {source_file}"
                            )
                        continue
                    inline_values = [chunk.content_base64 for chunk in chunks if chunk.content_base64 is not None]
                    if inline_values:
                        expected_bytes = base64.b64decode(inline_values[0], validate=True)
                        if source.read_bytes() != expected_bytes:
                            raise SemanticProtocolError(
                                f"stale semantic operation: source changed: {source_file}"
                            )
                        continue
                    if any(chunk.media_type for chunk in chunks):
                        # Older self-contained binary chunks may carry only a
                        # media type. There is no source representation to
                        # compare, so the graph fingerprint remains the only
                        # available freshness guard.
                        continue
                    current_bytes = source.read_bytes()
                    expected_bytes = "".join(chunk.text for chunk in chunks).encode("utf-8")
                    if current_bytes != expected_bytes:
                        raise SemanticProtocolError(
                            f"stale semantic operation: source changed: {source_file}"
                        )

            if not resume_from_committed_graph:
                from graphify.build import build_merge
                from graphify.graph_fingerprint import graph_fingerprint as _graph_fingerprint
                from networkx.readwrite import json_graph

                merged = build_merge(
                    [result],
                    graph_file,
                    directed=current_directed,
                    dedup=True,
                    root=root,
                )
                # Write the journal BEFORE graph.json: a crash after this
                # point but before the application marker leaves a record
                # that lets the next apply() recognize its own committed
                # write instead of raising "stale operation".
                write_json_atomic(
                    journal_path,
                    {
                        "operation_id": operation_id,
                        "expected_pre_fingerprint": preparation.graph_fingerprint,
                        "expected_post_fingerprint": _graph_fingerprint(merged),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                try:
                    data = json_graph.node_link_data(merged, edges="links")
                except TypeError:
                    data = json_graph.node_link_data(merged)
                hyperedges = list(getattr(merged, "graph", {}).get("hyperedges", []))
                data["hyperedges"] = hyperedges
                if isinstance(data.get("graph"), dict):
                    data["graph"]["hyperedges"] = hyperedges
                write_json_atomic(graph_file, data, ensure_ascii=False, indent=2)

            changed_sources = sorted({
                str(item.get("source_file"))
                for bucket in ("nodes", "hyperedges")
                for item in result.get(bucket, [])
                if isinstance(item, dict) and item.get("source_file")
            })
            state_sync: dict[str, Any] = {
                "cache": {"status": "skipped", "reason": "root not supplied"},
                "manifest": {"status": "skipped", "reason": "root not supplied"},
            }
            if root is not None:
                source_root = Path(root).resolve()
                # The client result is already schema-validated and source-scoped;
                # these writes reuse Graphify's established cache/manifest helpers
                # so a later incremental extract sees the applied result as the
                # current semantic generation.
                try:
                    from graphify.cache import save_semantic_cache

                    cached = save_semantic_cache(
                        result.get("nodes", []),
                        result.get("edges", []),
                        result.get("hyperedges", []),
                        root=source_root,
                        # cache_dir() appends graphify-out/ to its cache root,
                        # matching extract's existing output layout.  A custom
                        # graph file outside that layout uses its containing
                        # directory directly.
                        cache_root=(
                            graph_file.parent.parent
                            if graph_file.parent.name == GRAPHIFY_OUT
                            else graph_file.parent
                        ),
                        allowed_source_files=preparation.allowed_sources,
                        prompt=preparation.prompt_context,
                    )
                    state_sync["cache"] = {"status": "updated", "files": cached}
                except Exception as exc:  # noqa: BLE001 - graph application stays usable
                    state_sync["cache"] = {"status": "error", "error": str(exc)}

                try:
                    from graphify.detect import save_manifest

                    semantic_files: dict[str, list[str]] = {
                        "document": [],
                        "paper": [],
                        "image": [],
                    }
                    output_sources = {
                        (source_root / source).resolve()
                        if not Path(source).is_absolute()
                        else Path(source).resolve()
                        for source in changed_sources
                    }
                    for source in sorted(output_sources, key=lambda path: path.as_posix()):
                        if not source.is_file():
                            continue
                        suffix = source.suffix.lower()
                        kind = (
                            "paper" if suffix == ".pdf"
                            else "image" if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}
                            else "document"
                        )
                        semantic_files[kind].append(str(source))
                    save_manifest(
                        semantic_files,
                        manifest_path=str(graph_file.parent / "manifest.json"),
                        kind="semantic",
                        root=source_root,
                    )
                    state_sync["manifest"] = {
                        "status": "updated",
                        "files": sum(len(paths) for paths in semantic_files.values()),
                    }
                except Exception as exc:  # noqa: BLE001 - graph application stays usable
                    state_sync["manifest"] = {"status": "error", "error": str(exc)}

            applied = {
                "protocol": preparation.to_dict()["protocol"],
                "operation_id": operation_id,
                "transaction_id": operation_id,
                "graph_path": str(graph_file),
                "graph_fingerprint": GraphQueryService.from_path(graph_file).graph_fingerprint,
                "result_fingerprint": submission["result_fingerprint"],
                "changed_sources": changed_sources,
                "state_sync": state_sync,
                "status": "applied",
            }
            write_json_atomic(application_path, applied, ensure_ascii=False, indent=2)
            journal_path.unlink(missing_ok=True)
            return applied
