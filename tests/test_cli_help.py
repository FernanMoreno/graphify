"""`graphify --help` must list user-facing commands that dispatch_command implements.

#3140: the top-level listing in graphify/__main__.py is hand-maintained and
drifted from dispatch_command() — prs, provider, and 7 of 8 export formats
never appeared. Precedent: #2071 / PR #2075 (one usage line + stdout assert).
"""
from __future__ import annotations

import subprocess
import sys

import pytest

PYTHON = sys.executable


def test_help_lists_prs_provider_and_export_formats():
    """#3140: `graphify --help` must advertise prs, provider, and all export formats."""
    r = subprocess.run(
        [PYTHON, "-m", "graphify", "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"--help should exit 0: {r.stderr}"
    out = r.stdout
    assert "  prs" in out, "`graphify --help` must list prs (#3140)"
    assert "provider" in out, "`graphify --help` must list provider (#3140)"
    for fmt in (
        "html",
        "callflow-html",
        "obsidian",
        "wiki",
        "svg",
        "graphml",
        "neo4j",
        "falkordb",
    ):
        assert f"export {fmt}" in out, (
            f"`graphify --help` must list export {fmt} (#3140)"
        )
    # Silent hook internals — deliberately excluded from user-facing help.
    assert "hook-check" not in out
    assert "hook-guard" not in out


@pytest.mark.parametrize(
    "argv, expected_usage",
    [
        (["semantic", "--help"], "usage: graphify semantic"),
        (["embeddings", "--help"], "usage: graphify embeddings"),
        (["semantic", "prepare", "--help"], "usage: graphify semantic prepare"),
    ],
)
def test_semantic_and_embeddings_help_reach_their_own_parsers(argv, expected_usage):
    """BUGS.md B-006: the universal help guard in __main__.py used to intercept
    -h/--help for every command except a hardcoded exemption list, so
    `graphify semantic --help` / `graphify embeddings --help` printed the
    generic "Run 'graphify --help' for full usage." line instead of the real
    argparse-generated usage from semantic_cli.py / embedding_cli.py."""
    r = subprocess.run(
        [PYTHON, "-m", "graphify", *argv],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"--help should exit 0: {r.stderr}"
    assert expected_usage in r.stdout, r.stdout
    assert "Run 'graphify --help' for full usage." not in r.stdout


def test_print_help_is_independently_callable():
    """specs/006 (CODE_IMPROVEMENTS.md #6): the static usage text is a named,
    directly-callable function, not inline in _run_cli()."""
    import io
    from contextlib import redirect_stdout
    from graphify.__main__ import _print_help

    buf = io.StringIO()
    with redirect_stdout(buf):
        _print_help()
    out = buf.getvalue()
    assert out.startswith("Usage: graphify <command>")
    assert "install [--platform P]" in out
