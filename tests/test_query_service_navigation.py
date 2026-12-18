"""GraphQueryService's BFS (query_graph_structured's traversal) must not have
unbounded cost: no depth cap and no hub-skip meant a client-supplied depth
plus one hub node in the frontier could expand every neighbor of every
frontier node with no brake, unlike the free-text query_graph tool (serve.py's
_bfs/_dfs), which already caps depth at 6 and skips expanding through
high-degree hub nodes (p99 of the degree distribution, floored at 50)."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph
import pytest


def _write(tmp_path: Path, graph: nx.Graph) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    return path


def test_depth_above_cap_raises_value_error(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    graph_path = _write(tmp_path, g)

    with pytest.raises(ValueError, match="depth"):
        GraphQueryService.from_path(graph_path).query("a", depth=7)


def test_limit_above_cap_raises_value_error(tmp_path: Path):
    """Bug-hunt regression: `limit` was only checked for < 1, no upper bound.
    A client-supplied limit=10**9 returned a multi-megabyte JSON payload on
    this repo's own graph (measured: 2.4MB at depth=6). 1000 matches the
    existing clamp graphify/cli.py's own internal caller already applies
    (`limit=max(1, min(1000, budget))`), so it can't break that caller."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    graph_path = _write(tmp_path, g)

    with pytest.raises(ValueError, match="limit"):
        GraphQueryService.from_path(graph_path).query("a", limit=1001)


def test_query_service_rejects_non_object_graph_root(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    graph_path = tmp_path / "graph.json"
    graph_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        GraphQueryService.from_path(graph_path)


def test_limit_at_cap_is_allowed(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", limit=1000)
    assert result.nodes[0].node_id == "a"


def test_depth_at_cap_is_allowed(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=6)
    assert result.nodes[0].node_id == "a"


def _hub_fixture() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_node("seed", label="Seed", source_file="seed.py")
    g.add_node("hub", label="Hub", source_file="hub.py")
    g.add_node("target", label="Target", source_file="target.py")
    g.add_edge("seed", "hub", relation="calls")
    g.add_edge("seed", "target", relation="calls")
    for i in range(50):
        flood_id = f"flood_{i}"
        g.add_node(flood_id, label=flood_id, source_file=f"{flood_id}.py")
        g.add_edge("hub", flood_id, relation="calls")
    return g


def test_hub_node_neighbors_are_not_expanded_through(tmp_path: Path):
    """hub has degree 51 (>= the floor(50) hub threshold) and is not a seed,
    so its 50 flood_* neighbors must not appear in the result at all — only
    hub itself (a direct neighbor of the seed) and target (reached via a
    normal, non-hub edge) should show up."""
    from graphify.query_service import GraphQueryService

    graph_path = _write(tmp_path, _hub_fixture())

    result = GraphQueryService.from_path(graph_path).query(
        "seed", depth=2, limit=100, strategy="graph",
    )

    node_ids = {n.node_id for n in result.nodes}
    assert "hub" in node_ids
    assert "target" in node_ids
    assert not any(nid.startswith("flood_") for nid in node_ids)


def test_seed_itself_is_never_skipped_even_if_a_hub(tmp_path: Path):
    """A hub-degree seed must still expand normally — the hub-skip only
    applies to non-seed nodes encountered during traversal (matches
    serve.py's _bfs: `if n not in seed_set and G.degree(n) >= hub_threshold`)."""
    from graphify.query_service import GraphQueryService

    g = _hub_fixture()
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query(
        "hub", depth=1, limit=100, strategy="graph",
    )

    node_ids = {n.node_id for n in result.nodes}
    assert any(nid.startswith("flood_") for nid in node_ids)


def test_non_string_node_ids_do_not_crash_the_query(tmp_path: Path):
    """Bug-hunt regression: a graph.json with integer node ids (valid
    node-link JSON — graphify's own builder always emits strings, but a
    third-party graph might not) raised NetworkXError: the node 1 is not in
    the digraph. The BM25 ranking stringifies node ids for the QueryNode/
    QueryEdge output contract (typed `str`), but that stringified id then
    got used for graph lookups (self.graph.degree/_adjacent/nodes[id])
    against a graph whose real keys were still ints — "1" != 1 as a dict
    key. from_path must normalize every node id to str once at load time so
    the rest of the pipeline stays internally consistent."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node(1, label="one", source_file="a.py")
    g.add_node(2, label="two", source_file="b.py")
    g.add_edge(1, 2, relation="calls", confidence="EXTRACTED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("one", depth=1, limit=10)

    node_ids = {n.node_id for n in result.nodes}
    assert node_ids == {"1", "2"}
    assert all(isinstance(nid, str) for nid in node_ids)
    assert len(result.edges) == 1
    assert result.edges[0].source == "1"
    assert result.edges[0].target == "2"


def test_in_memory_non_string_node_ids_do_not_crash_the_query():
    """The in-memory constructor must keep the same string-ID contract as from_path."""
    from graphify.query_service import GraphQueryService

    graph = nx.DiGraph()
    graph.add_node(1, label="one", source_file="a.py")
    graph.add_node(2, label="two", source_file="b.py")
    graph.add_edge(1, 2, relation="calls")

    result = GraphQueryService(graph).query("one", depth=1, limit=10)

    assert {node.node_id for node in result.nodes} == {"1", "2"}
