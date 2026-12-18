"""query_graph_structured's QueryResult carries confidence/relation edges
between its returned nodes, at parity with the free-text query_graph tool
(_subgraph_to_text already shows confidence inline; the structured JSON path
had no edges at all). Confidence is an edge-level attribute in graphify's
schema, so the structured path can only expose it once edges exist."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


def _write(tmp_path: Path, graph: nx.Graph) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    return path


def test_edges_field_includes_confidence_and_relation(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("auth", label="Authentication", source_file="auth.py")
    g.add_node("db", label="Database", source_file="db.py")
    g.add_edge("auth", "db", relation="calls", confidence="EXTRACTED",
               context="direct call", source_location="L12")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("authentication", depth=1, limit=10)

    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.source == "auth"
    assert edge.target == "db"
    assert edge.relation == "calls"
    assert edge.confidence == "EXTRACTED"
    assert edge.context == "direct call"
    assert edge.source_location == "L12"


def test_edges_field_serializes_via_to_dict(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("auth", label="Authentication", source_file="auth.py")
    g.add_node("db", label="Database", source_file="db.py")
    g.add_edge("auth", "db", relation="calls", confidence="INFERRED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("authentication", depth=1, limit=10)
    data = result.to_dict()

    assert data["edges"] == [{
        "source": "auth", "target": "db", "relation": "calls",
        "confidence": "INFERRED", "context": None, "source_location": None,
    }]


def test_induced_edge_between_two_result_nodes_is_included_even_off_traversal_path(tmp_path: Path):
    """auth->cache is a cross-edge between two nodes that both land in the
    result via the seed's own neighborhood, but the traversal only records
    the tree edge that *discovers* each node (auth->db, auth->cache) unless
    an induced-edges pass adds edges between already-visited siblings too."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("auth", label="Authentication", source_file="auth.py")
    g.add_node("db", label="Database", source_file="db.py")
    g.add_node("cache", label="Cache", source_file="cache.py")
    g.add_edge("auth", "db", relation="calls", confidence="EXTRACTED")
    g.add_edge("auth", "cache", relation="calls", confidence="EXTRACTED")
    g.add_edge("db", "cache", relation="invalidates", confidence="INFERRED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("authentication", depth=1, limit=10)

    pairs = {(e.source, e.target) for e in result.edges}
    assert ("db", "cache") in pairs


def test_self_loop_is_excluded_from_edges(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("recurse", label="Recurse", source_file="recurse.py")
    g.add_edge("recurse", "recurse", relation="calls", confidence="EXTRACTED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("recurse", depth=1, limit=10)

    assert result.edges == ()


def test_directed_edge_pair_is_not_deduplicated_against_its_reverse(tmp_path: Path):
    """Mutual recursion / circular imports: a->b and b->a are genuinely
    distinct directed edges and must both survive, matching
    _complete_induced_edges' documented dedup key for directed graphs."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    g.add_node("b", label="B", source_file="b.py")
    g.add_edge("a", "b", relation="calls", confidence="EXTRACTED")
    g.add_edge("b", "a", relation="calls", confidence="EXTRACTED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=1, limit=10)

    pairs = {(e.source, e.target) for e in result.edges}
    assert ("a", "b") in pairs
    assert ("b", "a") in pairs


def test_src_tgt_hint_corrects_direction_on_undirected_graph(tmp_path: Path):
    """On an undirected graph, storage order (u, v) is not necessarily the
    true logical direction; a valid _src/_tgt hint on the edge (stashed at
    build time, graphify/build.py:1023) must win."""
    from graphify.query_service import GraphQueryService

    g = nx.Graph()
    g.add_node("caller", label="Caller", source_file="caller.py")
    g.add_node("callee", label="Callee", source_file="callee.py")
    # Stored as (callee, caller) — backwards from the true call direction —
    # with _src/_tgt correcting it back to caller->callee.
    g.add_edge("callee", "caller", relation="calls", confidence="EXTRACTED",
               _src="caller", _tgt="callee")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("caller", depth=1, limit=10)

    assert len(result.edges) == 1
    assert result.edges[0].source == "caller"
    assert result.edges[0].target == "callee"


def test_stale_src_tgt_hint_is_ignored(tmp_path: Path):
    """A _src/_tgt pair that doesn't name this edge's actual endpoints (hand-
    edited or adversarial graph.json) must fall back to storage order rather
    than KeyError on an unknown node id."""
    from graphify.query_service import GraphQueryService

    g = nx.Graph()
    g.add_node("a", label="A", source_file="a.py")
    g.add_node("b", label="B", source_file="b.py")
    g.add_edge("a", "b", relation="calls", confidence="EXTRACTED",
               _src="a", _tgt="somewhere-else")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=1, limit=10)

    assert len(result.edges) == 1
    assert {result.edges[0].source, result.edges[0].target} == {"a", "b"}


def test_no_edges_when_result_is_a_single_node(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("lonely", label="Lonely", source_file="lonely.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("lonely", depth=1, limit=10)

    assert result.edges == ()


def test_edge_direction_survives_an_undirected_graph_json_regardless_of_node_id_order(tmp_path: Path):
    """graphify writes most graphs with "directed": false (arc order is
    still meaningful — a "calls" edge always has a true caller and callee,
    "directed": false only means the storage doesn't duplicate the relation
    in reverse). networkx.node_link_graph builds a plain nx.Graph from that,
    which discards which endpoint was `source` vs `target` in the JSON —
    G.edges() then returns whichever order the graph happens to store
    internally, not the true arc order. "zebra" sorts after "apple", so a
    naive `G.edges(sorted(node_ids))` fallback reports this edge backwards
    unless the loader preserves real arc order (graphify/serve.py's
    _load_graph does this by forcing directed=True at parse time — this
    reproduces the same real-graph.json shape, not a DiGraph fixture)."""
    from graphify.query_service import GraphQueryService

    g = nx.Graph()
    g.add_node("zebra", label="Zebra", source_file="zebra.py")
    g.add_node("apple", label="Apple", source_file="apple.py")
    g.add_edge("zebra", "apple", relation="calls", confidence="EXTRACTED")
    path = tmp_path / "graph.json"
    data = json_graph.node_link_data(g, edges="links")
    assert data["directed"] is False  # sanity: this is the real graphify.json shape
    path.write_text(json.dumps(data), encoding="utf-8")

    result = GraphQueryService.from_path(path).query("zebra", depth=1, limit=10)

    assert len(result.edges) == 1
    assert result.edges[0].source == "zebra"
    assert result.edges[0].target == "apple"


def test_bfs_still_finds_a_predecessor_only_node_on_an_undirected_graph_json(tmp_path: Path):
    """Regression guard for the fix to the test above: if the loader starts
    forcing directed=True to preserve arc order, the BFS must still walk
    both directions for a graph that was logically undirected on disk — a
    node reachable only via an edge pointing INTO it (its only stored edge
    has it as `target`) must still be found, not silently dropped because a
    DiGraph's plain .neighbors() only walks successors."""
    from graphify.query_service import GraphQueryService

    g = nx.Graph()
    g.add_node("caller", label="Caller", source_file="caller.py")
    g.add_node("callee", label="Callee", source_file="callee.py")
    g.add_edge("caller", "callee", relation="calls", confidence="EXTRACTED")
    path = tmp_path / "graph.json"
    data = json_graph.node_link_data(g, edges="links")
    assert data["links"][0]["source"] == "caller" and data["links"][0]["target"] == "callee"
    path.write_text(json.dumps(data), encoding="utf-8")

    # Seed directly on "callee" (the target endpoint, no outgoing edges of
    # its own) — "caller" must still show up via the reverse walk.
    result = GraphQueryService.from_path(path).query("callee", depth=1, limit=10)

    node_ids = {n.node_id for n in result.nodes}
    assert "caller" in node_ids


def test_reversing_src_tgt_hints_on_a_digraph_do_not_double_emit(tmp_path: Path):
    """Bug-hunt regression: dedup was keyed on storage order (u, v) but the
    emitted tuple used the (possibly hint-reversed) direction. Two stored
    edges a->b and b->a that both carry the SAME _src/_tgt hint (a
    hand-edited/adversarial graph.json — graphify's own builder always sets
    _src == the edge's own storage source, so this can't happen from a real
    build) produced two identical-looking QueryEdge entries instead of
    deduping to one, because the dedup key never saw the correction."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    g.add_node("b", label="B", source_file="b.py")
    g.add_edge("a", "b", relation="calls", confidence="EXTRACTED", _src="b", _tgt="a")
    g.add_edge("b", "a", relation="calls", confidence="EXTRACTED", _src="b", _tgt="a")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=1, limit=10)

    pairs = [(e.source, e.target) for e in result.edges]
    assert pairs == [("b", "a")]


def test_non_hashable_src_tgt_hint_does_not_crash(tmp_path: Path):
    """Bug-hunt regression: `{src, tgt} != {u, v}` raises TypeError:
    unhashable type when a hand-edited graph.json has a list for _src (valid
    JSON, invalid graphify semantics). The existing stale-hint test only
    covers a string that fails to match — this covers a value the equality
    check can't even attempt."""
    from graphify.query_service import GraphQueryService

    g = nx.Graph()
    g.add_node("a", label="A", source_file="a.py")
    g.add_node("b", label="B", source_file="b.py")
    g.add_edge("a", "b", relation="calls", confidence="EXTRACTED", _src=["a"])
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=1, limit=10)

    assert len(result.edges) == 1
    assert {result.edges[0].source, result.edges[0].target} == {"a", "b"}


def test_null_relation_stays_none_not_the_string_none(tmp_path: Path):
    """Bug-hunt regression: `str(data.get("relation", ""))` turns a JSON
    `null` relation into the literal string "None" (str(None) == "None"),
    inconsistent with confidence/context/source_location, which all pass
    None through untouched via plain `.get(...)`."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    g.add_node("b", label="B", source_file="b.py")
    g.add_edge("a", "b", relation=None, confidence="EXTRACTED")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("a", depth=1, limit=10)

    assert len(result.edges) == 1
    assert result.edges[0].relation != "None"
