"""Dependency-neutral graph content fingerprints."""

from __future__ import annotations

import hashlib
import json

import networkx as nx


def graph_fingerprint(graph: nx.Graph) -> str:
    """Hash graph topology and user data, excluding runtime-only attributes."""
    nodes = []
    for node_id, attrs in graph.nodes(data=True):
        clean = {key: value for key, value in attrs.items() if not str(key).startswith("_")}
        nodes.append((str(node_id), clean))
    edges = []
    if graph.is_multigraph():
        for source, target, key, attrs in graph.edges(keys=True, data=True):
            clean = {name: value for name, value in attrs.items() if not str(name).startswith("_")}
            edges.append((str(source), str(target), str(key), clean))
    else:
        for source, target, attrs in graph.edges(data=True):
            clean = {name: value for name, value in attrs.items() if not str(name).startswith("_")}
            edges.append((str(source), str(target), clean))
    # A graph loaded through the directed=True load-time trick (see
    # graphify/serve.py's _load_graph and query_service.py's from_path,
    # #2309/#2487) reports is_directed()==True even for a logically
    # undirected graph.json; _logical_directed carries the real value so a
    # fingerprint stays comparable to one computed on an honestly-loaded
    # graph with the same content.
    directed = graph.graph.get("_logical_directed", graph.is_directed())
    payload = {"directed": directed, "nodes": sorted(nodes), "edges": sorted(edges)}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
