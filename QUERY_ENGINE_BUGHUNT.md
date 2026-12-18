# Query engine bug-hunt + BM25 — tracking doc

Batch worked 2026-08-31/09-01, triggered by "sigue buscando bugs" on `graphify/query_service.py`
(the `query_graph_structured` MCP tool's implementation) and `graphify/watch.py`'s `--ui` port-error
handling, both freshly written earlier in this session and never independently reviewed. An
adversarial review (fresh subagent, no prior context) found 9 findings; investigating the root
cause of the Critical one led to discovering a second, separate, pre-existing bug in
`graphify/serve.py`'s `_bfs`/`_dfs` (the free-text `query_graph` tool's traversal engine). A
follow-up request ("BM25 + embeddings, eso sería muy potente") added real BM25 lexical scoring on
top of the same fix. **Nothing in this doc has been committed** — see Status at the bottom.

## Findings from the adversarial review (`graphify/query_service.py`, `graphify/watch.py`)

| # | Severity | What | Fix |
|---|----------|------|-----|
| 1 | **Critical** | `_induced_edges` reported edge direction backwards for **45.4%** of edges on this repo's own graph.json (measured). `load_node_link_graph` respects `"directed": false` and builds a plain `nx.Graph`, which drops true arc order; `G.edges(sorted(node_ids))` then returns whichever order the graph stores internally (effectively alphabetical), not the real relation direction. `_src`/`_tgt` hints don't rescue it — `export.py` strips them from every real graph.json (see the dead-code investigation below). | `GraphQueryService.from_path` now mirrors `graphify/serve.py`'s `_load_graph` (#2309/#2487): forces `directed=True` at parse time so storage order *is* true arc order, and stashes the JSON's real value as `_logical_directed` for dedup/traversal logic downstream. Re-measured on the same graph: **0 reversed**. |
| 2 | Important | Forcing `directed=True` turns `self.graph.neighbors()` into successors-only — a node reachable only via a predecessor edge (its sole stored edge has it as `target`) silently vanished from BFS results. | New `_adjacent(graph, node_id)` helper walks `successors()+predecessors()` when directed, used by the BFS loop. Mirrors `graphify/serve.py`'s existing `_subgraph_to_text`'s `_adj()` closure (which already did this correctly for hop-distance re-ranking, just never for actual traversal — see the serve.py section below). |
| 3 | Important | `watch.py`'s `except OSError` handler (commit 6aaf6c1, itself unreviewed) checked `exc.errno == errno.EADDRINUSE`. Verified against a real Windows CPython 3.13 install: `ThreadingHTTPServer`'s `SO_REUSEADDR` makes a genuinely-busy port raise **WSAEACCES** (errno 13, winerror 10013), not WSAEADDRINUSE (winerror 10048) — the fix silently regressed the Windows error message back to the generic "failed to start" text. | Checks `exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) in (10048, 10013)`. WSAEACCES is ambiguous with "no permission for this port" on Windows, but "likely in use" is still the more actionable message for the default/user-chosen (non-privileged) ports this flag targets. |
| 4 | Important | `socket.bind()` raises `OverflowError` (not `OSError`) for a `--port` outside 0-65535 — escaped the `except OSError` entirely, crashed with a raw traceback, skipped `observer.stop()/join()`. | `except (OSError, OverflowError)`; the `OverflowError` branch prints a clear `invalid --port N` message and exits 1 before the `.errno` access that only makes sense for the `OSError` case. |
| 5 | Important | `limit` had no upper bound (`_MAX_DEPTH` existed, no `_MAX_LIMIT`) — `limit=10**9` returned a **2.4MB** JSON payload on this repo's graph. | `_MAX_LIMIT = 1000`, matching the clamp `graphify/cli.py`'s own internal caller already applied (`limit=max(1, min(1000, budget))`) — chosen so the cap can't break that existing caller. |
| 6 | Minor | MCP schema's `strategy` enum omitted `graph+lexical`, even though it's a real, reachable value (the embedding-unavailable fallback sets `effective_strategy = "graph+lexical"` internally, and `graphify query --json --strategy graph+lexical` already worked outside MCP). | Added to the enum in `serve.py`'s tool schema. |
| 7 | Minor | `_induced_edges`'s dedup key used storage order `(u, v)`, but the emitted tuple used the (possibly hint-reversed) `_src`/`_tgt` direction — two stored edges `a->b` and `b->a` sharing the same reversing hint produced two apparent duplicates instead of deduping to one. | Dedup key now computed from the final, hint-corrected `(src, tgt)`, not storage order. |
| 8 | Minor | `{src, tgt} != {u, v}` raised `TypeError: unhashable type` for a hand-edited `_src` holding a list. | Wrapped in `try/except TypeError`, falls back to storage order (same as an invalid/stale hint). |
| 9 | Minor | `str(data.get("relation", ""))` turned a JSON `null` relation into the literal string `"None"` — inconsistent with `confidence`/`context`/`source_location`, which all pass `None` through untouched. | `str(data.get("relation") or "")`. |

## Separate bug found while investigating #1/#2 — `graphify/serve.py`

Not part of the reviewed diff; pre-existing, unrelated to this session's new code, found by tracing
why `directed=True` needed careful handling.

- **`_bfs`/`_dfs` (the free-text `query_graph` MCP tool's traversal engine) walked `G.neighbors(n)`
  — successors-only on the graph `_load_graph` already force-loads as directed. Verified empirically
  on this repo's own graph: a node with 3 real incoming `calls` edges and 0 outgoing found **0
  neighbors** via `_bfs`. `_subgraph_to_text`'s `_adj()` closure already walked both directions
  correctly for hop-distance *re-ranking*, but that only re-ranks nodes `_bfs`/`_dfs` already found —
  it can't rank nodes they never discovered.
  - **Fix:** hoisted a shared module-level `_adjacent(G, n)` (successors+predecessors when
    directed), used by `_bfs`, `_dfs`, and `_subgraph_to_text` (replacing its nested `_adj`
    closure — DRY, and the duplication is plausibly why the desync happened in the first place).
- **Self-inflicted regression, caught immediately by the existing integration test
  `test_query_graph_text_makes_exactly_one_score_query_call`:** `_bfs`/`_dfs` recorded discovered
  edges as `(n, neighbor)` — valid when `neighbor` came from `successors()`, but when it came from
  `predecessors()` the real stored arc is `(neighbor, n)`, and `(n, neighbor)` is not a real edge —
  `_subgraph_to_text`'s `G[u][v]` edge-data lookup raised `KeyError`.
  - **Fix:** new `_true_edge(G, n, neighbor)` returns the valid storage-order tuple (checks
    `G.has_edge(n, neighbor)`, falls back to `(neighbor, n)` for directed graphs where it doesn't
    hold); `_bfs`/`_dfs` use it instead of the raw tuple.

## Dead-code investigation — `_src`/`_tgt` (not a bug)

Confirmed correct by design, not left broken: `graphify/build.py` (#1061) stashes `_src`/`_tgt`
because `nx.Graph` (undirected) storage can canonicalize/collapse endpoint order during the build
pipeline. `graphify/export.py:373-380` (#563) explicitly `pop`s `_src`/`_tgt` and writes them back
into `source`/`target` *before* serializing — the exported `graph.json`'s `source`/`target` fields
already carry the corrected direction. Finding #1's fix (forcing `directed=True` at load) is the
correct complementary mechanism that trusts this already-correct field. The `_src`/`_tgt` fallback
that remains in `_induced_edges` is legitimate defensive code for **non-graphify** graph.json files
(hand-edited, third-party) that never went through `export.py`'s pop-and-restore step — inert on
graphify's own output by design, not dead in a bad sense.

## Follow-up: re-parse-on-every-call perf fix

`_tool_query_graph_structured` called `GraphQueryService.from_path(active_graph_path)`, independently
re-reading and re-parsing `graph.json` from disk on every MCP call — measured 0.42s of pure
load+fingerprint per call on this repo's graph — even though `call_tool`'s dispatcher already
loaded/cached `G` for the exact same path via `_select_graph()` a moment earlier (`_GraphContextCache`
is mtime+size keyed, so the cache hit is nearly free; the redundant cost was 100% `from_path`'s own
independent, uncached read). Confirmed `G` is guaranteed loaded and current by the time the handler
runs (`_select_graph` is called before every non-`protocol_tool` handler, `query_graph_structured`
included, and raises before reaching the handler if no graph is available).

**Fix:** `GraphQueryService(G, graph_path=active_graph_path)` — the direct constructor — instead of
`.from_path()`. Verified red→green by manually reverting the one-line change and re-running the new
regression test (`tests/test_serve_http.py::test_query_graph_structured_reuses_the_already_loaded_graph`,
which monkeypatches `GraphQueryService.from_path` to record calls and asserts zero).

Trade-off accepted: `_load_graph`'s `G` does not carry the non-string-node-id normalization
`from_path` gained from finding #10 below — but no other MCP tool in `serve.py` has that
normalization either, so this keeps `query_graph_structured` consistent with the rest of the file's
existing (graphify-own-output) assumptions. The `from_path`-based robustness still fully applies to
any non-MCP/library caller (e.g. `graphify query --json` in `cli.py`).

## Requested improvement: real BM25 (not part of the bug-hunt, added on request)

`_query_with_strategy`'s lexical scoring was `len(matched) + 1000 if exact-match + 100 per term in
label` — no IDF, no term-frequency saturation, no document-length normalization. Replaced with a
proper BM25 (`k1=1.5`, `b=0.75`) over the same substring-match semantics (a query term still matches
inside a longer word, same as before — BM25 replaces the *score*, not which nodes match), computed
in a new `_bm25_rank(graph, terms)` function. The explicit exact-label/id-match bonus (+1000) is kept
on top of the BM25 score, since seed selection (top-3 ranked nodes become BFS roots) relies on an
exact symbol-name query reliably seeding that symbol first — not something BM25's raw score alone
guarantees when another node matches more distinct terms. `hybrid`'s existing hybrid fusion
architecture (0.50 lexical / 0.35 embedding / 0.15 graph-distance, reciprocal-rank weighted) is
unchanged — BM25 is now genuinely the lexical half of it, not just a name.

## Minor #10 (fixed last, after the rest of this doc was already drafted): non-string node ids

A `graph.json` with integer node ids (valid node-link JSON; graphify's own builder always emits
strings, so this only bites third-party graphs) raised `NetworkXError: The node 1 is not in the
digraph.` — BM25 ranking stringifies node ids for the `QueryNode`/`QueryEdge` `str`-typed contract,
but that stringified id then got used for graph lookups (`self.graph.degree`, `_adjacent`,
`self.graph.nodes[id]`) against a graph whose real keys were still ints.

**Fix:** `GraphQueryService.from_path` normalizes every node id to `str` once at load time
(`nx.relabel_nodes`, guarded to skip the common already-string case) so the rest of the pipeline can
assume string ids unconditionally.

## Status

- All 9 review findings + the 2 serve.py bugs + the perf follow-up + BM25: implemented, TDD'd,
  verified. 191+ new/changed tests across `tests/test_query_service_{edges,navigation,bm25}.py`,
  `tests/test_watch.py`, `tests/test_serve.py`, `tests/test_serve_http.py`.
- Full project suite: 5333 passed (the one unrelated failure — stray `dotnet build` artifacts under
  `tests/fixtures/obj/` from an external process on this machine — cleaned, confirmed unrelated
  across multiple runs this session).
- `uv run lint-imports`: 7 kept, 0 broken, every time this was re-checked.
- **Nothing committed.** `graphify/query_service.py` remains untracked in git (explicit decision:
  "no comitear nada de este feature" — it's a large pre-existing uncommitted file this session's
  work extends, not something authored fresh here). `graphify/serve.py`, `graphify/watch.py`,
  `graphify/cli.py` carry the same pre-existing massive uncommitted drift documented earlier this
  session. All bug-hunt/BM25 changes sit as further uncommitted deltas on top of that drift.
- Documented in `README.md` (BM25/RRF fusion, `edges`/confidence, depth/limit caps) and
  `ARCHITECTURE.md` (`query_service.py` row). No CHANGELOG.md entry (tied to this project's
  version-bump process, not mine to add unprompted). No dedicated spec/design doc — this file is it.

## Explicitly not fixed (not bugs, or out of scope)

- `_src`/`_tgt` "dead code" — confirmed correct by design, see above.
- Re-parse-on-every-call — fixed (see Follow-up section); listed here only for completeness since
  it was originally flagged alongside the dead-code item as "not correctness, can wait."
- Host-header validation / DNS-rebinding hardening on the `--watch --ui` local dev server — standard
  risk profile for local dev tooling, no spec requirement, real mitigation is a separate hardening
  task (from the earlier `--watch --ui` final review, not this bug-hunt).
- 20 of 31 translated READMEs have no CLI cheat-sheet section to add BM25/edges documentation into.
