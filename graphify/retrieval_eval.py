"""Comparable, honest retrieval evaluation for Graphify."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Iterable

from graphify.query_service import GraphQueryService


DATASET_PROTOCOL = "graphify.retrieval-dataset.v1"
_CATEGORIES = frozenset({
    "code-symbol", "architecture-call-path", "document-concept", "cross-file-document"
})


def _index_details(
    graph_path: str | Path,
    embedding_root: str | Path | None,
) -> dict[str, Any]:
    """Describe the optional sidecar without turning absence into quality zero."""
    root = (
        Path(embedding_root).resolve()
        if embedding_root is not None
        else Path(graph_path).resolve().parent / "retrieval"
    )
    try:
        from graphify.embeddings import load_embedding_index

        index = load_embedding_index(root, graph_path=graph_path)
    except Exception as exc:
        return {"status": "unavailable", "root": str(root), "reason": str(exc)}
    manifest = index.manifest
    files: list[Path] = []
    for key in ("vector_file", "ids_file"):
        value = manifest.get(key)
        if isinstance(value, str):
            candidate = (root / value).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
            files.append(candidate)
    for name in ("embeddings.current", "embeddings.manifest.json"):
        files.append(root / name)
    disk_bytes = sum(path.stat().st_size for path in files if path.is_file())
    build = manifest.get("build") if isinstance(manifest.get("build"), dict) else {}
    return {
        "status": "available",
        "root": str(root),
        "model_id": manifest.get("model_id"),
        "dimensions": manifest.get("dimensions"),
        "count": manifest.get("count"),
        "build_time_ms": build.get("elapsed_ms"),
        "disk_bytes": disk_bytes,
        "memory_bytes": int(index.vectors.nbytes),
        "source_fingerprint": manifest.get("source_fingerprint"),
    }


def _dataset(path: str | Path) -> tuple[dict[str, Any], str]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid retrieval dataset: {path}") from exc
    if not isinstance(payload, dict) or payload.get("protocol") != DATASET_PROTOCOL:
        raise ValueError(f"retrieval dataset must use {DATASET_PROTOCOL}")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("retrieval dataset needs a non-empty cases array")
    ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]:
            raise ValueError("retrieval cases need unique ids")
        if case["id"] in ids:
            raise ValueError(f"duplicate retrieval case id: {case['id']}")
        ids.add(case["id"])
        if not isinstance(case.get("query"), str) or not case["query"].strip():
            raise ValueError(f"retrieval case {case['id']} has an empty query")
        if case.get("category") not in _CATEGORIES:
            raise ValueError(f"retrieval case {case['id']} has an invalid category")
        expected_ids = case.get("expected_node_ids", [])
        expected_sources = case.get("expected_source_files", [])
        if not isinstance(expected_ids, list) or not isinstance(expected_sources, list) or not (expected_ids or expected_sources):
            raise ValueError(f"retrieval case {case['id']} has no expected relevance")
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, hashlib.sha256(encoded).hexdigest()


def _relevant_nodes(service: GraphQueryService, case: dict[str, Any]) -> set[str]:
    ids = {str(value) for value in case.get("expected_node_ids", [])}
    sources = {str(value) for value in case.get("expected_source_files", [])}
    if sources:
        ids.update(
            str(node_id)
            for node_id, attrs in service.graph.nodes(data=True)
            if str(attrs.get("source_file") or "") in sources
        )
    return ids


def _metrics(found: list[str], relevant: set[str], k: int) -> dict[str, float]:
    ranked = found[:k]
    hits = [index for index, node_id in enumerate(ranked) if node_id in relevant]
    recall = len(set(ranked) & relevant) / len(relevant) if relevant else 0.0
    mrr = 1.0 / (hits[0] + 1) if hits else 0.0
    dcg = sum(1.0 / math.log2(index + 2) for index in hits)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    return {"recall": recall, "mrr": mrr, "ndcg": dcg / ideal if ideal else 0.0}


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((percentile / 100) * (len(ordered) - 1)))))
    return ordered[index]


def evaluate_retrieval(
    graph_path: str | Path,
    dataset_path: str | Path,
    *,
    strategies: Iterable[str] = ("graph", "lexical", "graph+lexical", "embedding", "hybrid"),
    k_values: Iterable[int] = (5, 10),
    embedding_root: str | Path | None = None,
) -> dict[str, Any]:
    dataset, dataset_fingerprint = _dataset(dataset_path)
    service = GraphQueryService.from_path(graph_path)
    ks = sorted({int(k) for k in k_values})
    if not ks or ks[0] < 1:
        raise ValueError("k values must be positive")
    selected = list(dict.fromkeys(str(strategy) for strategy in strategies))
    index = _index_details(graph_path, embedding_root)
    report: dict[str, Any] = {
        "protocol": "graphify.retrieval-report.v1",
        "dataset_protocol": DATASET_PROTOCOL,
        "dataset_fingerprint": dataset_fingerprint,
        "graph_fingerprint": service.graph_fingerprint,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "settings": {
            "strategies": selected,
            "k": ks,
            "depth": 2,
            "candidate_limit": max(ks),
        },
        "index": index,
        "complete": True,
        "strategies": {},
    }
    for strategy in selected:
        per_case: list[dict[str, Any]] = []
        latencies: list[float] = []
        fallback_count = 0
        incomplete = False
        incomplete_reasons: set[str] = set()
        for case in dataset["cases"]:
            started = time.perf_counter()
            try:
                result = service.query(
                    case["query"],
                    depth=2,
                    limit=max(ks),
                    strategy=strategy,
                    embedding_root=embedding_root,
                    query_vector=case.get("query_vector"),
                )
            except Exception as exc:
                result = None
                fallback = str(exc)
            else:
                fallback = result.fallback_reason
            latency = (time.perf_counter() - started) * 1000
            latencies.append(latency)
            if fallback:
                fallback_count += 1
            case_incomplete = strategy in {"embedding", "hybrid"} and (
                result is None or result.strategy not in {"embedding", "hybrid"}
            )
            if case_incomplete:
                incomplete = True
                incomplete_reasons.add(fallback or "embedding strategy did not produce embedding results")
            found = [] if result is None else [node.node_id for node in result.nodes]
            relevant = _relevant_nodes(service, case)
            found_nodes = [service.graph.nodes[node_id] for node_id in found if node_id in service.graph]
            relevant_sources = {
                str(service.graph.nodes[node_id].get("source_file") or "")
                for node_id in relevant
                if node_id in service.graph and service.graph.nodes[node_id].get("source_file")
            }
            found_sources = {
                str(attrs.get("source_file") or "")
                for attrs in found_nodes
                if attrs.get("source_file")
            }
            relevant_communities = {
                str(service.graph.nodes[node_id].get("community_name", service.graph.nodes[node_id].get("community")))
                for node_id in relevant
                if node_id in service.graph
                and service.graph.nodes[node_id].get("community_name", service.graph.nodes[node_id].get("community")) is not None
            }
            found_communities = {
                str(attrs.get("community_name", attrs.get("community")))
                for attrs in found_nodes
                if attrs.get("community_name", attrs.get("community")) is not None
            }
            case_metrics = {f"k@{k}": _metrics(found, relevant, k) for k in ks}
            per_case.append({
                "id": case["id"],
                "category": case["category"],
                "fallback_reason": fallback,
                "status": "incomplete" if case_incomplete else "complete",
                "metrics": None if case_incomplete else case_metrics,
                "coverage": {
                    "source": len(found_sources & relevant_sources) / len(relevant_sources) if relevant_sources else 0.0,
                    "community": len(found_communities & relevant_communities) / len(relevant_communities) if relevant_communities else 0.0,
                },
                "latency_ms": latency,
            })
        categories: dict[str, dict[str, Any]] = {}
        for category in sorted({case["category"] for case in per_case}):
            category_cases = [case for case in per_case if case["category"] == category]
            category_incomplete = [case for case in category_cases if case["metrics"] is None]
            category_result: dict[str, Any] = {
                "status": "incomplete" if category_incomplete else "complete",
                "cases": len(category_cases),
                "complete_cases": len(category_cases) - len(category_incomplete),
                "incomplete_reasons": sorted({
                    str(case["fallback_reason"])
                    for case in category_incomplete
                    if case["fallback_reason"]
                }),
            }
            if not category_incomplete:
                for k in ks:
                    rows = [case["metrics"][f"k@{k}"] for case in category_cases]
                    category_result[f"k@{k}"] = {
                        metric: sum(row[metric] for row in rows) / len(rows)
                        for metric in ("recall", "mrr", "ndcg")
                    }
            categories[category] = category_result
        summary = None if incomplete else {}
        if summary is not None:
            for k in ks:
                rows = [case["metrics"][f"k@{k}"] for case in per_case]
                summary[f"k@{k}"] = {
                    metric: sum(row[metric] for row in rows) / len(rows)
                    for metric in ("recall", "mrr", "ndcg")
                }
        coverage = {
            metric: sum(case["coverage"][metric] for case in per_case) / len(per_case)
            for metric in ("source", "community")
        }
        report["strategies"][strategy] = {
            "status": "incomplete" if incomplete else "complete",
            "fallback_count": fallback_count,
            "incomplete_reasons": sorted(incomplete_reasons),
            "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95)},
            "coverage": coverage,
            "categories": categories,
            "index": index if strategy in {"embedding", "hybrid"} else None,
            "cases": per_case,
        }
        if summary is not None:
            report["strategies"][strategy].update(summary)
        report["complete"] = report["complete"] and not incomplete
    return report
