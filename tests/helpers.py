"""Shared test helpers.

CODE_IMPROVEMENTS.md #7: `_labels()` was redefined near-identically across 20
test files. Investigation found 6 real variants (not near-identical copies as
originally assumed) — 4 of them duplicated verbatim across 2+ files, 2 unique
to a single file. Only the duplicated 4 are consolidated here; the two unique
ones stay local to their own test file (nothing to deduplicate).
"""


def labels_list(r: dict) -> list[str]:
    """Node labels, in extraction order. Duplicated (identically) in 12 files
    before this consolidation."""
    return [n["label"] for n in r["nodes"]]


def labels_set(r: dict) -> set[str]:
    """Node labels, deduplicated. Duplicated (identically) in 3 files."""
    return {n["label"] for n in r["nodes"]}


def labels_by_id(r: dict) -> dict[str, str]:
    """Node id -> label. Duplicated (identically) in 1 file beyond its
    original definition (2 total)."""
    return {n["id"]: n["label"] for n in r["nodes"]}


def labels_by_id_from_nodes(nodes: list[dict]) -> dict[str, str]:
    """Node id -> label, taking a bare node list (not a full extraction
    result dict) with a defensive `.get("label", "")`. Duplicated
    (identically) across 2 files."""
    return {n["id"]: str(n.get("label", "")) for n in nodes}
