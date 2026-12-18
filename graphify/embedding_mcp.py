"""Provider-neutral embedding operations intended for MCP registration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graphify.embeddings import EmbeddingJobStore, prepare_embedding_operation


def _path(value: str | Path | None, project: Path | None, default: Path | None = None) -> Path:
    if value is None:
        assert default is not None
        return default
    candidate = Path(value)
    if project is not None and not candidate.is_absolute():
        candidate = project / candidate
    return candidate.resolve()


def _paths(arguments: dict[str, Any]) -> tuple[Path | None, Path, Path]:
    project = Path(arguments["project_path"]).resolve() if arguments.get("project_path") else None
    graph = _path(
        arguments.get("graph_path"),
        project,
        project / "graphify-out" / "graph.json" if project else Path("graph.json").resolve(),
    )
    jobs = _path(
        arguments.get("jobs_root"),
        project,
        graph.parent / "embedding-jobs",
    )
    return project, graph, jobs


def embedding_prepare(arguments: dict[str, Any]) -> dict[str, Any]:
    _project, graph, jobs = _paths(arguments)
    return prepare_embedding_operation(
        graph,
        jobs_root=jobs,
        max_text_chars=int(arguments.get("max_text_chars", 8_000)),
    ).to_dict()


def embedding_submit(arguments: dict[str, Any]) -> dict[str, Any]:
    _project, _graph, jobs = _paths(arguments)
    operation_id = arguments.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("embedding_submit requires operation_id")
    raw = arguments.get("submission")
    if isinstance(raw, dict):
        submission = dict(raw)
        submission["operation_id"] = operation_id
    else:
        vectors = arguments.get("vectors")
        if not isinstance(vectors, list):
            raise ValueError("embedding_submit requires vectors or submission")
        submission = {
            "operation_id": operation_id,
            "client": arguments.get("client") if isinstance(arguments.get("client"), dict) else {"name": str(arguments.get("client", "generic-client"))},
            "model": arguments.get("model") if isinstance(arguments.get("model"), dict) else {"id": str(arguments.get("model", "unspecified-model"))},
            "vectors": vectors,
        }
        if arguments.get("vectors_fingerprint") is not None:
            submission["vectors_fingerprint"] = arguments["vectors_fingerprint"]
    return EmbeddingJobStore(jobs).submit(submission)


def embedding_apply(arguments: dict[str, Any]) -> dict[str, Any]:
    _project, graph, jobs = _paths(arguments)
    operation_id = arguments.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("embedding_apply requires operation_id")
    output = _path(arguments.get("output_root"), _project, graph.parent / "retrieval")
    model = arguments.get("model")
    return EmbeddingJobStore(jobs).apply(
        operation_id, graph, output_root=output, model=model if isinstance(model, str) else None
    )


def embedding_status(arguments: dict[str, Any]) -> dict[str, Any]:
    _project, _graph, jobs = _paths(arguments)
    operation_id = arguments.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("embedding_status requires operation_id")
    store = EmbeddingJobStore(jobs)
    store.load(operation_id)
    job_dir = jobs / operation_id
    # More than one model can now be submitted/applied for the same
    # operation_id (BUGS.md B-005), so status is reported per model instead
    # of a single bool.
    submitted = store._submitted_slugs(operation_id)
    applied = sorted(
        p.name[len("application."):-len(".json")]
        for p in job_dir.glob("application.*.json")
    ) if job_dir.is_dir() else []
    return {
        "operation_id": operation_id,
        "prepared": (job_dir / "request.json").is_file(),
        "submitted_models": submitted,
        "applied_models": applied,
    }
