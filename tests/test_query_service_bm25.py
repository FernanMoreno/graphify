"""GraphQueryService's lexical ranking uses real BM25 (IDF, TF saturation,
document-length normalization) instead of a fixed-bonus heuristic
(`len(matched) + 1000 if exact + 100 per label hit`), while preserving the
existing substring-match recall semantics and the exact-match seed
guarantee. Requested directly: BM25 is the missing piece to make graphify's
existing hybrid (lexical+embedding+graph fusion) genuinely BM25+embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


def _write(tmp_path: Path, graph: nx.Graph) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    return path


def test_rare_term_outranks_common_term_idf(tmp_path: Path):
    """IDF: a term appearing in only 1 of many nodes should score that node
    higher than a term appearing in most nodes would score its matches —
    the old heuristic had no document-frequency signal at all."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("rare_hit", label="zephyr_widget", source_file="a.py")
    for i in range(20):
        g.add_node(f"common_{i}", label=f"common_term_node_{i}", source_file="b.py")
    graph_path = _write(tmp_path, g)

    rare_result = GraphQueryService.from_path(graph_path).query("zephyr", depth=0, limit=1)
    common_result = GraphQueryService.from_path(graph_path).query("common", depth=0, limit=1)

    assert rare_result.nodes[0].score > common_result.nodes[0].score


def test_term_frequency_saturates_not_linear(tmp_path: Path):
    """TF saturation (k1): a document where the term appears many times
    should not score proportionally to occurrence count — BM25's diminishing
    returns caps the benefit of repetition, unlike the old heuristic's flat
    per-match count."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("few", label="widget widget", source_file="few.py")
    g.add_node("many", label="widget " * 50, source_file="many.py")
    for i in range(10):
        g.add_node(f"filler_{i}", label=f"filler node {i}", source_file="f.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("widget", depth=0, limit=10)
    scores = {n.node_id: n.score for n in result.nodes}

    # "many" (25x the occurrences of "few") must score higher (more tf is
    # still more relevant) but nowhere near 25x higher (saturation).
    assert scores["many"] > scores["few"]
    assert scores["many"] < scores["few"] * 5


def test_shorter_document_with_same_match_ranks_higher(tmp_path: Path):
    """Length normalization (b): a short, focused label matching the term
    once should outrank a long label that also matches it once but is
    diluted by unrelated content — the old heuristic had no length signal."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("short", label="parser", source_file="parser.py")
    g.add_node("long", label="parser " + "unrelated_padding_word " * 40, source_file="long.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("parser", depth=0, limit=10)
    scores = {n.node_id: n.score for n in result.nodes}

    assert scores["short"] > scores["long"]


def test_exact_label_match_still_wins_the_seed_slot(tmp_path: Path):
    """Seed selection (top-3 ranked nodes become BFS roots) must still
    reliably put an exact symbol-name match first, even when other nodes
    match more distinct query terms — this is the explicit +1000 bonus
    preserved on top of BM25, not something BM25's raw score guarantees."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("exact_hit", label="GraphQueryService", source_file="query_service.py")
    g.add_node("multi_term", label="graph query service helper utility class",
               source_file="unrelated_but_matches_more_words.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query(
        "GraphQueryService", depth=0, limit=10, strategy="lexical",
    )

    assert result.nodes[0].node_id == "exact_hit"


def test_substring_match_recall_is_unchanged(tmp_path: Path):
    """Matching itself must stay substring-based (not token-exact) — BM25
    replaces the SCORE, not which nodes are found. "auth" must still match
    inside "authentication.py", same as before this change."""
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    g.add_node("auth_mod", label="Authentication", source_file="authentication.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query("auth", depth=0, limit=10)

    assert len(result.nodes) == 1
    assert result.nodes[0].node_id == "auth_mod"


def test_bm25_rank_handles_empty_graph():
    from graphify.query_service import _bm25_rank
    import networkx as _nx

    assert _bm25_rank(_nx.DiGraph(), ["anything"]) == []


def test_bm25_rank_handles_no_terms(tmp_path: Path):
    from graphify.query_service import _bm25_rank

    g = nx.DiGraph()
    g.add_node("a", label="A", source_file="a.py")
    assert _bm25_rank(g, []) == []


def test_graph_plus_lexical_honors_limit_for_isolated_matches(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    g = nx.DiGraph()
    for i in range(10):
        g.add_node(f"n{i}", label="common", source_file=f"n{i}.py")
    graph_path = _write(tmp_path, g)

    result = GraphQueryService.from_path(graph_path).query(
        "common", depth=0, limit=10, strategy="graph+lexical"
    )

    assert len(result.nodes) == 10


def test_query_service_rejects_ids_colliding_after_string_normalization(tmp_path: Path):
    import pytest

    from graphify.query_service import GraphQueryService

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps({
            "directed": True,
            "nodes": [{"id": 1, "label": "integer"}, {"id": "1", "label": "string"}],
            "links": [],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="collid"):
        GraphQueryService.from_path(graph_path)


def test_query_service_normalizes_directional_hints_with_numeric_ids(tmp_path: Path):
    from graphify.query_service import GraphQueryService

    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps({
            "directed": True,
            "nodes": [{"id": 1, "label": "one"}, {"id": 2, "label": "two"}],
            "links": [{"source": 2, "target": 1, "_src": 1, "_tgt": 2, "relation": "calls"}],
        }),
        encoding="utf-8",
    )

    result = GraphQueryService.from_path(graph_path).query(
        "one two", depth=0, limit=2, strategy="lexical"
    )

    assert [(edge.source, edge.target) for edge in result.edges] == [("1", "2")]
