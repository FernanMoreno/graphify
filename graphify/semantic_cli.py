"""CLI for provider-neutral semantic preparation and application."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from graphify.semantic_jobs import SemanticJobStore
from graphify.semantic_service import prepare_semantic_operation


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphify semantic")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="prepare a client-executed extraction")
    prepare.add_argument("target")
    prepare.add_argument("--graph", type=Path)
    prepare.add_argument("--jobs", type=Path)
    prepare.add_argument("--root", type=Path)
    prepare.add_argument("--chunk-chars", type=int, default=20_000)
    prepare.add_argument("--deep", action="store_true")

    submit = sub.add_parser("submit", help="validate and persist a client result")
    submit.add_argument("--jobs", type=Path, required=True)
    submit.add_argument("--operation-id", required=True)
    submit.add_argument("--result", type=Path, required=True)
    submit.add_argument("--client", default="generic-client")
    submit.add_argument("--model", default="unspecified-model")

    apply = sub.add_parser("apply", help="apply a persisted result to graph.json")
    apply.add_argument("--jobs", type=Path, required=True)
    apply.add_argument("--operation-id", required=True)
    apply.add_argument("--graph", type=Path, required=True)
    apply.add_argument("--root", type=Path)
    apply.add_argument(
        "--model",
        help="select which submitted model's result to apply, when more than one "
        "model has been submitted for this operation-id",
    )
    return parser


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc


def run_semantic_cli(argv: list[str]) -> dict[str, Any]:
    """Run one semantic subcommand and return the machine-readable payload."""
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        preparation = prepare_semantic_operation(
            args.target,
            graph_path=args.graph,
            jobs_root=args.jobs,
            root=args.root,
            chunk_chars=args.chunk_chars,
            deep=args.deep,
        )
        payload = preparation.to_dict()
    elif args.command == "submit":
        payload = _read_json(args.result)
        if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
            submission = dict(payload)
            submission["operation_id"] = args.operation_id
        elif isinstance(payload, dict):
            submission = {
                "operation_id": args.operation_id,
                "client": {"name": args.client},
                "model": {"id": args.model},
                "result": payload,
            }
        else:
            raise ValueError("semantic result file must contain a JSON object")
        payload = SemanticJobStore(args.jobs).submit(submission)
    else:
        payload = SemanticJobStore(args.jobs).apply(
            args.operation_id,
            args.graph,
            root=args.root,
            model=args.model,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return payload
