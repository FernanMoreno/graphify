"""CLI for explicit client/Ollama embedding index operations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from graphify.embeddings import (
    ClientEmbeddingProvider,
    EmbeddingJobStore,
    OllamaEmbeddingProvider,
    prepare_embedding_operation,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphify embeddings")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("graph")
    prepare.add_argument("--jobs", type=Path)
    prepare.add_argument("--max-text-chars", type=int, default=8_000)
    submit = sub.add_parser("submit")
    submit.add_argument("--jobs", type=Path, required=True)
    submit.add_argument("--operation-id", required=True)
    submit.add_argument("--vectors", type=Path, required=True)
    submit.add_argument("--client", default="generic-client")
    submit.add_argument("--model", default="unspecified-model")
    apply = sub.add_parser("apply")
    apply.add_argument("--jobs", type=Path, required=True)
    apply.add_argument("--operation-id", required=True)
    apply.add_argument("--graph", type=Path, required=True)
    apply.add_argument("--output", type=Path)
    apply.add_argument(
        "--model",
        help="select which submitted model's vectors to apply, when more than one "
        "model has been submitted for this operation-id",
    )
    build = sub.add_parser("build")
    build.add_argument("graph")
    build.add_argument("--provider", choices=["ollama"], required=True)
    build.add_argument("--model", required=True)
    build.add_argument("--jobs", type=Path)
    build.add_argument("--output", type=Path)
    build.add_argument(
        "--base-url",
        default=os.environ.get(
            "OLLAMA_EMBEDDING_BASE_URL",
            os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ),
    )
    build.add_argument("--timeout", type=float, default=60.0)
    return parser


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc


def run_embedding_cli(argv: list[str]) -> dict[str, Any]:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        preparation = prepare_embedding_operation(
            args.graph, jobs_root=args.jobs, max_text_chars=args.max_text_chars
        )
        payload = preparation.to_dict()
    elif args.command == "submit":
        raw = _read_json(args.vectors)
        if isinstance(raw, dict) and isinstance(raw.get("vectors"), list):
            submission = dict(raw)
            submission["operation_id"] = args.operation_id
        elif isinstance(raw, list):
            submission = {
                "operation_id": args.operation_id,
                "client": {"name": args.client},
                "model": {"id": args.model},
                "vectors": raw,
            }
        else:
            raise ValueError("embedding vectors file must contain a JSON array or submission object")
        payload = EmbeddingJobStore(args.jobs).submit(submission)
    elif args.command == "apply":
        output = args.output or args.graph.resolve().parent / "retrieval"
        payload = EmbeddingJobStore(args.jobs).apply(
            args.operation_id, args.graph, output_root=output, model=args.model
        )
    else:
        if args.provider != "ollama":
            raise ValueError(f"unsupported embedding provider: {args.provider}")
        preparation = prepare_embedding_operation(args.graph, jobs_root=args.jobs)
        provider = OllamaEmbeddingProvider(args.base_url, args.model, timeout=args.timeout)
        vectors = provider.embed([item.text for item in preparation.items])
        jobs = args.jobs or Path(args.graph).resolve().parent / "embedding-jobs"
        store = EmbeddingJobStore(jobs)
        store.submit({
            "operation_id": preparation.operation_id,
            "client": {"name": "graphify"},
            "model": {"id": args.model, "provider": "ollama"},
            "vectors": [
                {"node_id": item.node_id, "vector": vector}
                for item, vector in zip(preparation.items, vectors, strict=True)
            ],
        })
        output = args.output or Path(args.graph).resolve().parent / "retrieval"
        payload = store.apply(preparation.operation_id, args.graph, output_root=output)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return payload
