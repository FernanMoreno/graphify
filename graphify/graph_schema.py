"""Shared normalization for graph records crossing extraction boundaries."""

from __future__ import annotations

import sys


def coerce_id(value: object) -> object:
    """Return a string for a numeric id while preserving other values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    return str(value)


def is_hashable(value: object) -> bool:
    """Return whether *value* can be used as a node/reference key."""
    try:
        hash(value)
    except TypeError:
        return False
    return True


def coerce_hyperedge_member_refs(he: dict, members: list) -> list:
    """Coerce hyperedge members to hashable scalar ids, deduped in order."""
    seen: set = set()
    coerced: list = []
    for ref in members:
        if isinstance(ref, dict):
            inner = coerce_id(ref.get("id"))
            if inner in (None, "") or not is_hashable(inner):
                print(
                    f"[graphify] WARNING: hyperedge "
                    f"'{he.get('id', '?')}' has a member object with no usable "
                    f"'id' ({ref!r}); dropping that member.",
                    file=sys.stderr,
                )
                continue
            ref = inner
        elif not is_hashable(ref):
            print(
                f"[graphify] WARNING: hyperedge "
                f"'{he.get('id', '?')}' has an unusable member reference "
                f"{ref!r}; dropping that member.",
                file=sys.stderr,
            )
            continue
        if ref in seen:
            continue
        seen.add(ref)
        coerced.append(ref)
    return coerced
