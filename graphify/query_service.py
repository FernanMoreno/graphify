"""Transport-independent graph loading and bounded lexical/graph queries."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from graphify.paths import load_node_link_graph, normalize_graph_node_ids
from graphify.graph_fingerprint import graph_fingerprint
from graphify.graph_limits import enforce_graph_file_size_cap


# Matches graphify/serve.py's _tool_query_graph clamp (`min(depth, 6)`) so
# the structured/JSON MCP tool has the same worst-case traversal bound as
# the free-text one, instead of accepting any client-supplied depth.
_MAX_DEPTH = 6

# Matches the clamp graphify/cli.py's own internal caller already applies
# (`limit=max(1, min(1000, budget))`) — an uncapped limit let a client-
# supplied value like 10**9 return a multi-megabyte JSON payload straight
# into the MCP caller's context.
_MAX_LIMIT = 1000

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "the",
        "to", "what", "when", "where", "which", "who", "why", "with",
    }
)


@dataclass(frozen=True, slots=True)
class QueryNode:
    node_id: str
    label: str
    source_file: str
    community: str | int | None
    score: float
    distance: int
    provenance: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QueryEdge:
    source: str
    target: str
    relation: str
    confidence: str | None
    context: str | None
    source_location: str | None


@dataclass(frozen=True, slots=True)
class QueryResult:
    strategy: str
    nodes: tuple[QueryNode, ...]
    graph_fingerprint: str
    graph_path: str | None = None
    fallback_reason: str | None = None
    index_model: str | None = None
    index_fingerprint: str | None = None
    edges: tuple[QueryEdge, ...] = ()

    def to_dict(self) -> dict:
        result = asdict(self)
        result["nodes"] = [asdict(node) for node in self.nodes]
        result["edges"] = [asdict(edge) for edge in self.edges]
        return result


def _stable_graph_fingerprint(graph: nx.Graph) -> str:
    """Compatibility alias for the neutral fingerprint implementation."""
    return graph_fingerprint(graph)


def _query_terms(question: str) -> list[str]:
    terms = [token.lower() for token in _TOKEN_RE.findall(question)]
    content = [term for term in terms if term not in _STOPWORDS]
    return content or terms


_BM25_K1 = 1.5
_BM25_B = 0.75


def _bm25_rank(graph: nx.Graph, terms: list[str]) -> list[tuple[float, str, tuple[str, ...]]]:
    """BM25-ranked nodes matching at least one query term, most relevant first.

    Each node's "document" is `label + source_file + node_id` lowercased —
    the same string the old heuristic scorer searched. Matching and term
    frequency both use substring containment/count (not token-exact
    matching), preserving the existing recall behavior (a query term "auth"
    still matches inside "authentication.py") — BM25 replaces only the
    *scoring* of already-matched nodes: real IDF (a rare term outweighs a
    common one), TF saturation (a term appearing 50 times doesn't dominate
    50x over 5 times), and document-length normalization (a short label
    matching a term scores higher than a long one matching it once), none
    of which the old `len(matched) + fixed bonuses` heuristic had.

    An explicit exact label/id match bonus is preserved on top of the BM25
    score: seed selection (the top-3 ranked nodes become BFS roots) relies
    on a query for an exact symbol name reliably seeding that symbol first,
    which BM25's score alone doesn't guarantee when another node matches
    more distinct terms.
    """
    if not terms:
        return []
    docs: list[tuple[str, str, str, int]] = []  # node_id, label_lower, searchable, doc_len
    total_len = 0
    doc_freq = {term: 0 for term in terms}
    for node_id, attrs in graph.nodes(data=True):
        label = str(attrs.get("label") or node_id)
        source = str(attrs.get("source_file") or "")
        searchable = f"{label} {source} {node_id}".lower()
        doc_len = len(searchable)
        docs.append((str(node_id), label.lower(), searchable, doc_len))
        total_len += doc_len
        for term in terms:
            if term in searchable:
                doc_freq[term] += 1
    n_docs = len(docs)
    if n_docs == 0:
        return []
    avgdl = (total_len / n_docs) or 1
    idf = {
        term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
        for term, df in doc_freq.items()
    }

    ranked: list[tuple[float, str, tuple[str, ...]]] = []
    for node_id, label_lower, searchable, doc_len in docs:
        matched = tuple(term for term in terms if term in searchable)
        if not matched:
            continue
        score = 0.0
        for term in matched:
            tf = searchable.count(term)
            denom = tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * doc_len / avgdl)
            score += idf[term] * (tf * (_BM25_K1 + 1)) / denom
        if any(term == label_lower or term == node_id.lower() for term in matched):
            score += 1000.0
        ranked.append((score, node_id, matched))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked


def _induced_edges(graph: nx.Graph, node_ids: set[str]) -> tuple[QueryEdge, ...]:
    """All edges between two nodes in `node_ids` (the induced subgraph over
    the query result, not just a traversal tree), each carrying its
    confidence so structured/JSON consumers get the same reliability signal
    the free-text query_graph tool already shows inline (mirrors
    graphify/serve.py's _complete_induced_edges + _subgraph_to_text).

    Self-loops are skipped. Dedup keys on the ordered pair for directed
    graphs and the unordered pair otherwise, so a->b and b->a on a DiGraph
    (mutual recursion, circular imports) both survive as distinct edges.
    Direction honors a valid _src/_tgt hint stashed on the edge at build
    time (graphify/build.py); an invalid/stale hint whose pair doesn't name
    this edge's actual endpoints falls back to storage order.
    """
    # `graph.is_directed()` is always True post-load (from_path forces it to
    # preserve arc order) — the JSON's own value, stashed as
    # `_logical_directed`, is what actually distinguishes a genuinely
    # directed relation from an undirected one stored this way. Falls back
    # to `graph.is_directed()` for a graph built directly (bypassing
    # from_path), e.g. in tests.
    directed = graph.graph.get("_logical_directed", graph.is_directed())

    def _key(u: str, v: str):
        return (u, v) if directed else frozenset((u, v))

    seen: set = set()
    result: list[QueryEdge] = []
    for u, v, data in graph.edges(sorted(node_ids), data=True):
        if u == v or v not in node_ids:
            continue
        src, tgt = data.get("_src", u), data.get("_tgt", v)
        try:
            hint_valid = {src, tgt} == {u, v}
        except TypeError:  # e.g. a hand-edited _src/_tgt holding an unhashable value
            hint_valid = False
        if not hint_valid:
            src, tgt = u, v
        # Dedup on the final (hint-corrected) direction, not storage order —
        # two stored edges (u,v) and (v,u) that both carry the same reversing
        # hint would otherwise share no dedup key and both survive as
        # apparent duplicates.
        key = _key(src, tgt)
        if key in seen:
            continue
        seen.add(key)
        result.append(QueryEdge(
            source=src,
            target=tgt,
            relation=str(data.get("relation") or ""),
            confidence=data.get("confidence"),
            context=data.get("context"),
            source_location=data.get("source_location"),
        ))
    return tuple(result)


def _adjacent(graph: nx.Graph, node_id: str):
    """Nodes connected to `node_id` in either direction.

    `graph.is_directed()` is always True post-load (from_path forces it to
    preserve arc order — see `_induced_edges`), so a plain `.neighbors()`
    call here would silently become successors-only: a node reachable only
    via an edge that points INTO it (its sole stored edge has it as
    `target`) would never be found by BFS. Matches graphify/serve.py's
    `_subgraph_to_text`'s `_adj()` helper, which walks both directions for
    exactly this reason.
    """
    if graph.is_directed():
        yield from graph.successors(node_id)
        yield from graph.predecessors(node_id)
    else:
        yield from graph.neighbors(node_id)


class GraphQueryService:
    """Read-only application service usable without MCP or an LLM runtime."""

    def __init__(self, graph: nx.Graph, *, graph_path: str | Path | None = None):
        # Keep the in-memory and from_path entry points on the same public
        # contract.  QueryNode/QueryEdge IDs are strings, so an int-keyed
        # third-party graph must be normalized before traversal looks up the
        # BM25-produced string IDs.
        self.graph = normalize_graph_node_ids(graph)
        self.graph_path = str(graph_path) if graph_path is not None else None
        self.graph_fingerprint = graph_fingerprint(self.graph)

    @classmethod
    def from_path(cls, graph_path: str | Path) -> "GraphQueryService":
        path = Path(graph_path)
        enforce_graph_file_size_cap(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("graph file root must be a JSON object")
        # Preserve each edge's true arc order: node_link_graph builds a plain
        # nx.Graph from "directed": false (graphify's normal shape — see
        # `write_json_atomic`'s callers), which drops which endpoint was
        # `source` vs `target`; G.edges() then returns whichever order the
        # graph happens to store internally, not the real relation direction.
        # Force directed=True at parse time — the same fix graphify/serve.py's
        # _load_graph already applies (#2309/#2487) — and stash the JSON's own
        # value so dedup/traversal logic downstream can still tell a
        # genuinely directed graph from an undirected one stored this way.
        logical_directed = bool(data.get("directed", False))
        data = {**data, "directed": True}
        graph = normalize_graph_node_ids(load_node_link_graph(data))
        # QueryNode.node_id / QueryEdge.source-target are typed `str`, and
        # every lookup downstream (self.graph.degree/nodes[id], _adjacent,
        # _induced_edges) uses the stringified id BM25 ranking hands back —
        # a graph.json with non-string ids (valid node-link JSON; graphify's
        # own builder always emits strings, but a third-party graph might
        # not) would otherwise NetworkXError the moment a lookup used "1"
        # against a graph keyed by the int 1. Normalize once, here, so the
        # rest of the pipeline can assume string ids unconditionally.
        graph.graph["_logical_directed"] = logical_directed
        return cls(graph, graph_path=path)

    def _query_with_strategy(
        self,
        question: str,
        *,
        depth: int = 1,
        limit: int = 20,
        strategy: str = "auto",
        embedding_root: str | Path | None = None,
        query_vector: list[float] | None = None,
    ) -> QueryResult:
        if depth < 0:
            raise ValueError("depth must be non-negative")
        if depth > _MAX_DEPTH:
            raise ValueError(f"depth must be <= {_MAX_DEPTH}")
        if limit < 1:
            raise ValueError("limit must be positive")
        if limit > _MAX_LIMIT:
            raise ValueError(f"limit must be <= {_MAX_LIMIT}")
        allowed_strategies = {"auto", "graph", "lexical", "graph+lexical", "embedding", "hybrid"}
        if strategy not in allowed_strategies:
            raise ValueError(f"unknown retrieval strategy: {strategy}")

        fallback_reason: str | None = None
        index_model: str | None = None
        index_fingerprint: str | None = None
        embedding_scores: dict[str, float] = {}
        embedding_index = None
        if strategy in {"auto", "embedding", "hybrid"}:
            try:
                from graphify.embeddings import load_embedding_index

                index_root = Path(embedding_root) if embedding_root is not None else (
                    Path(self.graph_path).resolve().parent / "retrieval"
                    if self.graph_path
                    else None
                )
                if index_root is None:
                    raise ValueError("no embedding index root configured")
                embedding_index = load_embedding_index(index_root, graph_path=self.graph_path)
                index_model = str(embedding_index.manifest.get("model_id") or "") or None
                index_fingerprint = str(embedding_index.manifest.get("source_fingerprint") or "") or None
                if query_vector is None:
                    raise ValueError("query embedding was not supplied")
                if not isinstance(query_vector, list) or len(query_vector) != embedding_index.vectors.shape[1]:
                    raise ValueError("query embedding dimensions do not match index")
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in query_vector):
                    raise ValueError("query embedding contains a non-finite value")
                vector = [float(value) for value in query_vector]
                norm = math.sqrt(sum(value * value for value in vector))
                if norm == 0:
                    raise ValueError("query embedding has zero magnitude")
                for index, node_id in enumerate(embedding_index.ids):
                    if node_id not in self.graph:
                        continue
                    row = embedding_index.vectors[index]
                    row_norm = float(sum(float(value) * float(value) for value in row) ** 0.5)
                    if row_norm:
                        embedding_scores[node_id] = sum(
                            vector[pos] * float(row[pos]) for pos in range(len(vector))
                        ) / (norm * row_norm)
                effective_strategy = "hybrid" if strategy == "auto" else strategy
            except Exception as exc:
                fallback_reason = f"embedding retrieval unavailable: {exc}"
                effective_strategy = "graph+lexical"
        else:
            effective_strategy = strategy

        terms = _query_terms(question)
        ranked = _bm25_rank(self.graph, terms)
        seeds = [node_id for _score, node_id, _matched in ranked[: min(3, len(ranked))]]

        # Hub threshold mirrors graphify/serve.py's _bfs/_dfs: p99 of the
        # degree distribution, floored at 50, so one high-degree node in the
        # frontier can't flood `distances` with an unbounded neighbor count.
        # Seeds are exempt — a hub-degree seed must still expand normally.
        seed_set = set(seeds)
        node_degrees = [self.graph.degree(n) for n in self.graph.nodes()]
        hub_threshold = max(50, sorted(node_degrees)[int(len(node_degrees) * 0.99)]) if node_degrees else 50

        distances: dict[str, int] = {node_id: 0 for node_id in seeds}
        frontier = list(seeds)
        for distance in range(1, depth + 1):
            next_frontier: list[str] = []
            for node_id in frontier:
                if node_id not in seed_set and self.graph.degree(node_id) >= hub_threshold:
                    continue
                for neighbor in _adjacent(self.graph, node_id):
                    neighbor = str(neighbor)
                    if neighbor not in distances:
                        distances[neighbor] = distance
                        next_frontier.append(neighbor)
            frontier = next_frontier

        ranked_by_id = {node_id: (score, matched) for score, node_id, matched in ranked}
        lexical_order = [node_id for _score, node_id, _matched in ranked]
        if effective_strategy == "embedding":
            ordered = sorted(
                embedding_scores,
                key=lambda node_id: (-embedding_scores[node_id], node_id),
            )[:limit]
        elif effective_strategy == "hybrid":
            embedding_order = [node_id for node_id, _score in sorted(
                embedding_scores.items(), key=lambda item: (-item[1], item[0])
            )]
            candidates = set(seeds) | set(distances) | set(lexical_order[: max(limit * 4, 20)])
            candidates.update(embedding_order[: max(limit * 4, 20)])
            lexical_rank = {node_id: index + 1 for index, node_id in enumerate(lexical_order)}
            embedding_rank = {node_id: index + 1 for index, node_id in enumerate(embedding_order)}
            graph_order = sorted(candidates, key=lambda node_id: (distances.get(node_id, depth + 1), node_id))
            graph_rank = {node_id: index + 1 for index, node_id in enumerate(graph_order)}
            fused = {
                node_id: (
                    (0.50 / (60 + lexical_rank[node_id]) if node_id in lexical_rank else 0.0)
                    + (0.35 / (60 + embedding_rank[node_id]) if node_id in embedding_rank else 0.0)
                    + (0.15 / (60 + graph_rank[node_id]) if node_id in graph_rank else 0.0)
                )
                for node_id in candidates
            }
            ordered = sorted(candidates, key=lambda node_id: (-fused[node_id], node_id))[:limit]
        elif effective_strategy == "lexical":
            ordered = lexical_order[:limit]
        elif effective_strategy == "graph":
            candidates = set(seeds) | set(distances)
            ordered = sorted(
                candidates,
                key=lambda node_id: (distances.get(node_id, depth + 1), -ranked_by_id.get(node_id, (0.0, ()))[0], node_id),
            )[:limit]
        else:
            # Keep the lexical pool in the graph+lexical fallback as well as
            # graph-expanded nodes. Without this, isolated lexical matches that
            # fall outside the three seed slots can never be returned, so a
            # caller asking for `limit=20` receives at most three nodes on a
            # disconnected graph.
            candidates = set(seeds) | set(distances) | set(lexical_order[: max(limit * 4, 20)])
            ordered = sorted(
                candidates,
                key=lambda node_id: (
                    -ranked_by_id.get(node_id, (0.0, ()))[0],
                    distances.get(node_id, depth + 1),
                    node_id,
                ),
            )[:limit]
        nodes = []
        for node_id in ordered:
            attrs = self.graph.nodes[node_id]
            score, matched = ranked_by_id.get(node_id, (0.0, ()))
            if effective_strategy == "embedding":
                score = embedding_scores[node_id]
            elif effective_strategy == "hybrid":
                score = fused[node_id]
            provenance = []
            if effective_strategy != "lexical":
                provenance.append("graph")
            if matched:
                provenance.append("lexical")
            if node_id in embedding_scores and effective_strategy in {"embedding", "hybrid"}:
                provenance.append("embedding")
            nodes.append(
                QueryNode(
                    node_id=node_id,
                    label=str(attrs.get("label") or node_id),
                    source_file=str(attrs.get("source_file") or ""),
                    community=attrs.get("community_name", attrs.get("community")),
                    score=score,
                    distance=distances.get(node_id, depth + 1),
                    provenance=tuple(provenance),
                )
            )
        return QueryResult(
            strategy=effective_strategy,
            nodes=tuple(nodes),
            graph_fingerprint=self.graph_fingerprint,
            graph_path=self.graph_path,
            fallback_reason=fallback_reason,
            index_model=index_model,
            index_fingerprint=index_fingerprint,
            edges=_induced_edges(self.graph, {n.node_id for n in nodes}),
        )

    def query(
        self,
        question: str,
        *,
        depth: int = 1,
        limit: int = 20,
        strategy: str = "auto",
        embedding_root: str | Path | None = None,
        query_vector: list[float] | None = None,
    ) -> QueryResult:
        return self._query_with_strategy(
            question,
            depth=depth,
            limit=limit,
            strategy=strategy,
            embedding_root=embedding_root,
            query_vector=query_vector,
        )
