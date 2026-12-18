"""Provider-neutral operations intended to be registered by any MCP host."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graphify.paths import GRAPHIFY_OUT
from graphify.semantic_jobs import SemanticJobStore
from graphify.semantic_service import prepare_semantic_operation


def _project_root(arguments: dict[str, Any]) -> Path | None:
    value = arguments.get("project_path")
    return Path(value).resolve() if value else None


def _path(value: str | Path | None, project: Path | None, default: Path | None = None) -> Path | None:
    if value is None:
        return default
    candidate = Path(value)
    return (project / candidate if project is not None and not candidate.is_absolute() else candidate).resolve()


def _target_project_root(arguments: dict[str, Any]) -> Path | None:
    target = arguments.get("target")
    if not isinstance(target, str) or not target:
        return None
    target_path = Path(target).resolve()
    probe = target_path.parent if target_path.is_file() else target_path
    for candidate in (probe, *probe.parents):
        if (candidate / GRAPHIFY_OUT / "graph.json").is_file():
            return candidate
    return None


def _defaults(arguments: dict[str, Any]) -> tuple[Path | None, Path, Path]:
    project = _project_root(arguments)
    if project is None and arguments.get("graph_path") is None:
        project = _target_project_root(arguments)
    graph = _path(
        arguments.get("graph_path"),
        project,
        project / GRAPHIFY_OUT / "graph.json" if project else None,
    )
    jobs = _path(
        arguments.get("jobs_root"),
        project,
        graph.parent / "semantic-jobs" if graph else Path("semantic-jobs").resolve(),
    )
    if jobs is None:
        jobs = Path("semantic-jobs").resolve()
    return project, graph or Path("graph.json").resolve(), jobs


def semantic_prepare(arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    project, graph, jobs = _defaults(args)
    target = args.get("target")
    if not isinstance(target, str) or not target:
        raise ValueError("semantic_prepare requires target")
    target_path = _path(target, project, Path(target).resolve())
    assert target_path is not None
    preparation = prepare_semantic_operation(
        target_path,
        graph_path=graph,
        jobs_root=jobs,
        root=_path(args.get("root"), project, project),
        chunk_chars=int(args.get("chunk_chars", 20_000)),
        deep=bool(args.get("deep", False)),
    )
    return preparation.to_dict()


def semantic_submit(arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    _project, _graph, jobs = _defaults(args)
    operation_id = args.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("semantic_submit requires operation_id")
    raw = args.get("submission")
    if isinstance(raw, dict):
        submission = dict(raw)
        submission["operation_id"] = operation_id
    else:
        result = args.get("result")
        if not isinstance(result, dict):
            raise ValueError("semantic_submit requires result or submission")
        submission = {
            "operation_id": operation_id,
            "client": args.get("client") if isinstance(args.get("client"), dict) else {"name": str(args.get("client", "generic-client"))},
            "model": args.get("model") if isinstance(args.get("model"), dict) else {"id": str(args.get("model", "unspecified-model"))},
            "result": result,
        }
        if args.get("result_fingerprint") is not None:
            submission["result_fingerprint"] = args["result_fingerprint"]
    return SemanticJobStore(jobs).submit(submission)


def semantic_apply(arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    project, graph, jobs = _defaults(args)
    operation_id = args.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("semantic_apply requires operation_id")
    model = args.get("model")
    return SemanticJobStore(jobs).apply(
        operation_id,
        graph,
        root=_path(args.get("root"), project, project),
        model=model if isinstance(model, str) else None,
    )


def semantic_status(arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    _project, _graph, jobs = _defaults(args)
    operation_id = args.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("semantic_status requires operation_id")
    store = SemanticJobStore(jobs)
    store.load(operation_id)
    job_dir = jobs / operation_id
    # More than one model can now submit/apply a result for the same
    # operation_id (BUGS.md B-005 shape), so status is reported per model
    # instead of a single bool.
    submitted = store._submitted_slugs(operation_id)
    applied = sorted(
        p.name[len("application."):-len(".json")]
        for p in job_dir.glob("application.*.json")
        if not p.name.startswith("application.pending.")
    ) if job_dir.is_dir() else []
    return {
        "operation_id": operation_id,
        "prepared": (job_dir / "request.json").is_file(),
        "submitted_models": submitted,
        "applied_models": applied,
    }
