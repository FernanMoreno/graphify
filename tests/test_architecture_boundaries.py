"""Regression tests for dependency direction at low-level boundaries."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _imports_module(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_paths_does_not_import_security():
    imports = _imports_module(ROOT / "graphify" / "paths.py")
    assert "graphify.security" not in imports


def test_markdown_extractor_does_not_import_orchestrator():
    imports = _imports_module(ROOT / "graphify" / "extractors" / "markdown.py")
    assert "graphify.extract" not in imports
    assert "graphify.cli" not in imports
    assert "graphify.__main__" not in imports
    assert "graphify.serve" not in imports


def test_llm_parser_does_not_import_graph_assembly():
    imports = _imports_module(ROOT / "graphify" / "llm.py")
    assert "graphify.build" not in imports


def test_cli_does_not_import_main_entrypoint():
    imports = _imports_module(ROOT / "graphify" / "cli.py")
    assert "graphify.__main__" not in imports


def test_query_service_is_independent_of_mcp_transport():
    imports = _imports_module(ROOT / "graphify" / "query_service.py")
    assert not any(name == "mcp" or name.startswith("mcp.") for name in imports)
    assert "graphify.serve" not in imports


def test_query_service_loads_and_queries_a_graph_without_mcp(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "directed": True,
                "nodes": [
                    {"id": "entry", "label": "main entry", "source_file": "main.py"},
                    {"id": "auth", "label": "authentication", "source_file": "auth.py"},
                ],
                "links": [{"source": "entry", "target": "auth", "relation": "calls"}],
            }
        ),
        encoding="utf-8",
    )
    service = GraphQueryService.from_path(graph_path)
    result = service.query("authentication", depth=1, limit=10)
    assert result.strategy == "graph+lexical"
    assert result.nodes[0].node_id == "auth"
    assert result.graph_fingerprint


@pytest.mark.parametrize("first", ["graphify.paths", "graphify.security"])
def test_graph_loader_works_independently_of_security_import_order(tmp_path: Path, first: str):
    importlib.import_module(first)
    from graphify.paths import load_node_link_graph

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "directed": True,
                "nodes": [{"id": "a"}, {"id": "b"}],
                "edges": [{"source": "a", "target": "b"}],
            }
        ),
        encoding="utf-8",
    )
    graph = load_node_link_graph(graph_path)
    assert graph.has_edge("a", "b")


def test_graph_loader_rejects_node_link_payload_without_nodes(tmp_path: Path):
    from graphify.paths import load_node_link_graph

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(json.dumps({"links": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="nodes"):
        load_node_link_graph(graph_path)


@pytest.mark.parametrize(
    "payload, match",
    [
        ({"nodes": ["a"], "links": []}, "node entries"),
        ({"nodes": [{}], "links": []}, "contain 'id'"),
        ({"nodes": [{"id": "a"}], "links": ["bad"]}, "edge entries"),
        ({"nodes": [{"id": "a"}], "links": [{"source": "a"}]}, "source.*target"),
        ({"nodes": [{"id": ["a"]}], "links": []}, "hashable"),
    ],
)
def test_graph_loader_rejects_malformed_node_link_entries(tmp_path: Path, payload: dict, match: str):
    from graphify.paths import load_node_link_graph

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_node_link_graph(graph_path)
