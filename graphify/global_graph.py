from __future__ import annotations
import json
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
import networkx as nx
from networkx.readwrite import json_graph as _jg

_GLOBAL_DIR = Path.home() / ".graphify"
_GLOBAL_GRAPH = _GLOBAL_DIR / "global-graph.json"
_GLOBAL_MANIFEST = _GLOBAL_DIR / "global-manifest.json"


def _load_manifest() -> dict:
    if _GLOBAL_MANIFEST.exists():
        try:
            loaded = json.loads(_GLOBAL_MANIFEST.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or not isinstance(loaded.get("repos"), dict):
                raise ValueError("manifest root must contain a 'repos' object")
            for tag, info in loaded["repos"].items():
                if not isinstance(info, dict):
                    raise ValueError(f"manifest repo entry {tag!r} must be an object")
                for field in ("source_path", "source_hash", "added_at"):
                    if field in info and not isinstance(info[field], str):
                        raise ValueError(f"manifest repo field {field!r} must be a string")
                for field in ("node_count", "edge_count"):
                    if field in info and (
                        isinstance(info[field], bool) or not isinstance(info[field], int)
                        or info[field] < 0
                    ):
                        raise ValueError(f"manifest repo field {field!r} must be a non-negative integer")
            loaded.setdefault("version", 1)
            return loaded
        except Exception as exc:
            # Don't silently wipe the user's manifest on a parse error: that
            # deletes every tracked repo. Back the bad file up and surface the
            # error so the user can recover or report it.
            backup = _GLOBAL_MANIFEST.with_suffix(
                _GLOBAL_MANIFEST.suffix + f".corrupt.{int(datetime.now(timezone.utc).timestamp())}"
            )
            try:
                _GLOBAL_MANIFEST.rename(backup)
                print(
                    f"[graphify global] manifest at {_GLOBAL_MANIFEST} failed to parse ({exc}); "
                    f"moved to {backup} and starting fresh. Restore from the backup if this was "
                    f"unexpected.",
                    file=sys.stderr,
                )
            except Exception as rename_exc:
                print(
                    f"[graphify global] manifest at {_GLOBAL_MANIFEST} failed to parse ({exc}) "
                    f"and could not be backed up ({rename_exc}). Starting fresh.",
                    file=sys.stderr,
                )
    return {"version": 1, "repos": {}}


def _save_manifest(manifest: dict) -> None:
    _GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    from graphify.paths import write_json_atomic
    write_json_atomic(_GLOBAL_MANIFEST, manifest, indent=2)


def _load_global_graph() -> nx.Graph:
    if _GLOBAL_GRAPH.exists():
        from graphify.security import check_graph_file_size_cap
        check_graph_file_size_cap(_GLOBAL_GRAPH)
        from graphify.paths import load_node_link_graph
        return load_node_link_graph(_GLOBAL_GRAPH)
    return nx.Graph()


def _save_global_graph(G: nx.Graph) -> None:
    _GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data = _jg.node_link_data(G, edges="links")
    except TypeError:
        data = _jg.node_link_data(G)
    from graphify.paths import write_json_atomic
    write_json_atomic(_GLOBAL_GRAPH, data, indent=2)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def global_add(source_path: Path, repo_tag: str) -> dict:
    """Add or update a project graph in the global graph.

    Returns a summary dict with keys: repo_tag, nodes_added, nodes_removed, skipped.
    Skipped=True means the source graph hasn't changed since last add.
    """
    from graphify.build import prefix_graph_for_global, prune_repo_from_graph

    if not source_path.exists():
        raise FileNotFoundError(f"graph not found: {source_path}")

    # Load source graph through the shared schema validator so malformed JSON
    # envelopes cannot escape as NetworkX AttributeError/KeyError tracebacks.
    from graphify.security import check_graph_file_size_cap
    check_graph_file_size_cap(source_path)
    # Apply the cap before hashing too: the old read_bytes()-based hash loaded
    # an oversized source completely into memory before the guard ran.
    src_hash = _file_hash(source_path)
    from graphify.paths import load_node_link_graph
    src_G = load_node_link_graph(source_path)

    # Prefix IDs for cross-project isolation
    prefixed = prefix_graph_for_global(src_G, repo_tag)

    # The global graph and manifest are a read-modify-write pair. Serialize the
    # whole transaction so concurrent repo updates cannot each read the same
    # graph and then silently discard the other's nodes (#global-rmw-race).
    from graphify.paths import file_lock
    with file_lock(_GLOBAL_GRAPH):
        manifest = _load_manifest()
        existing = manifest["repos"].get(repo_tag, {})
        existing_path = existing.get("source_path", "")
        if existing_path and existing_path != str(source_path.resolve()):
            print(
                f"[graphify global] warning: repo tag '{repo_tag}' previously pointed to "
                f"{existing_path!r}, now updating to {str(source_path.resolve())!r}. "
                f"Use --as <tag> to give it a different name.",
                file=sys.stderr,
            )
        if existing.get("source_hash") == src_hash:
            # The manifest is only a cache key; it cannot prove that the derived
            # global graph still exists and still contains this repository. A
            # deleted/corrupt graph (or a partial manual repair) must be rebuilt,
            # otherwise a healthy source is permanently reported as up to date.
            graph_is_usable = _GLOBAL_GRAPH.is_file()
            if graph_is_usable:
                try:
                    existing_global = _load_global_graph()
                    expected_nodes = int(existing.get("node_count", 0) or 0)
                    graph_is_usable = expected_nodes <= 0 or any(
                        data.get("repo") == repo_tag
                        for _, data in existing_global.nodes(data=True)
                    )
                except Exception:
                    graph_is_usable = False
            if graph_is_usable:
                return {"repo_tag": repo_tag, "nodes_added": 0, "nodes_removed": 0, "skipped": True}

        # Load global graph and prune stale nodes for this repo
        G = _load_global_graph()
        removed = prune_repo_from_graph(G, repo_tag)

        # Merge external-library nodes (no source_file) by label to avoid duplication
        external_labels = {
            d.get("label", ""): n
            for n, d in G.nodes(data=True)
            if not d.get("source_file") and d.get("label")
        }
        # Map each deduplicated external onto the existing global node so that
        # edges incident to it can be rewired instead of dropped.
        remap = {}
        for node, data in prefixed.nodes(data=True):
            if not data.get("source_file") and data.get("label") in external_labels:
                remap[node] = external_labels[data["label"]]

        # Compose: add prefixed nodes (except deduplicated externals) into global graph
        for node, data in prefixed.nodes(data=True):
            if node not in remap:
                G.add_node(node, **data)
        for u, v, data in prefixed.edges(data=True):
            u = remap.get(u, u)
            v = remap.get(v, v)
            if u != v:  # don't introduce self-loops via remapping
                G.add_edge(u, v, **data)

        added = prefixed.number_of_nodes() - len(remap)
        _save_global_graph(G)

        manifest["repos"][repo_tag] = {
            "added_at": datetime.now(timezone.utc).isoformat(),
            "source_path": str(source_path.resolve()),
            "node_count": added,
            "edge_count": prefixed.number_of_edges(),
            "source_hash": src_hash,
        }
        _save_manifest(manifest)

        return {"repo_tag": repo_tag, "nodes_added": added, "nodes_removed": removed, "skipped": False}


def global_remove(repo_tag: str) -> int:
    """Remove all nodes for repo_tag from the global graph. Returns count removed."""
    from graphify.build import prune_repo_from_graph

    from graphify.paths import file_lock
    with file_lock(_GLOBAL_GRAPH):
        manifest = _load_manifest()
        if repo_tag not in manifest["repos"]:
            raise KeyError(f"repo '{repo_tag}' not in global graph")

        G = _load_global_graph()
        removed = prune_repo_from_graph(G, repo_tag)
        _save_global_graph(G)

        del manifest["repos"][repo_tag]
        _save_manifest(manifest)
        return removed


def global_list() -> dict:
    """Return the manifest repos dict."""
    return _load_manifest().get("repos", {})


def global_path() -> Path:
    return _GLOBAL_GRAPH
