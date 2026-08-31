import json
from pathlib import Path

import pytest

from graphify.ui_server import render_status, render_graph_html


def test_render_status_missing_file_returns_null_mtime(tmp_path):
    body = render_status(tmp_path)
    assert json.loads(body) == {"mtime": None}


def test_render_status_existing_file_returns_its_mtime(tmp_path):
    html = tmp_path / "graph.html"
    html.write_text("<html><body></body></html>", encoding="utf-8")
    body = render_status(tmp_path)
    data = json.loads(body)
    assert data["mtime"] == pytest.approx(html.stat().st_mtime)


def test_render_graph_html_missing_file_serves_placeholder(tmp_path):
    body = render_graph_html(tmp_path).decode("utf-8")
    assert "No visualization available" in body
    assert "<html" in body.lower()


def test_render_graph_html_injects_poll_script_before_body_close(tmp_path):
    html = tmp_path / "graph.html"
    html.write_text("<html><body><div>graph</div></body></html>", encoding="utf-8")
    body = render_graph_html(tmp_path).decode("utf-8")
    assert "<div>graph</div>" in body  # original content untouched
    assert "fetch('/status')" in body
    assert body.index("fetch('/status')") < body.index("</body>")


def test_render_graph_html_does_not_modify_file_on_disk(tmp_path):
    html = tmp_path / "graph.html"
    original = "<html><body><div>graph</div></body></html>"
    html.write_text(original, encoding="utf-8")
    render_graph_html(tmp_path)
    assert html.read_text(encoding="utf-8") == original


def test_render_graph_html_handles_body_tag_missing(tmp_path):
    """Defensive fallback: an exported HTML with no </body> (future format
    change, or a hand-edited file) must not crash the server."""
    html = tmp_path / "graph.html"
    html.write_text("<html><p>no body tag</p></html>", encoding="utf-8")
    body = render_graph_html(tmp_path).decode("utf-8")
    assert "fetch('/status')" in body


import time
import urllib.request

from graphify.ui_server import serve_ui


def _get(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=2) as resp:
        return resp.status, resp.read()


def test_serve_ui_status_reflects_disk_changes(tmp_path):
    httpd = serve_ui(tmp_path, port=0, open_browser=False)
    try:
        host, port = httpd.server_address[0], httpd.server_address[1]
        base = f"http://{host}:{port}"

        status, body = _get(f"{base}/status")
        assert status == 200
        assert json.loads(body) == {"mtime": None}

        html = tmp_path / "graph.html"
        html.write_text("<html><body>v1</body></html>", encoding="utf-8")
        status, body = _get(f"{base}/status")
        assert status == 200
        assert json.loads(body)["mtime"] == pytest.approx(html.stat().st_mtime)

        status, body = _get(f"{base}/")
        assert status == 200
        assert b"fetch('/status')" in body
        assert b">v1<" in body
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_serve_ui_raises_oserror_on_port_already_bound(tmp_path):
    first = serve_ui(tmp_path, port=0, open_browser=False)
    try:
        bound_port = first.server_address[1]
        with pytest.raises(OSError):
            serve_ui(tmp_path, port=bound_port, open_browser=False)
    finally:
        first.shutdown()
        first.server_close()


def test_serve_ui_does_not_open_browser_when_disabled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("graphify.ui_server.webbrowser.open", lambda url: calls.append(url))
    httpd = serve_ui(tmp_path, port=0, open_browser=False)
    try:
        time.sleep(0.1)
        assert calls == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_serve_ui_opens_browser_when_enabled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("graphify.ui_server.webbrowser.open", lambda url: calls.append(url))
    httpd = serve_ui(tmp_path, port=0, open_browser=True)
    try:
        assert len(calls) == 1
        assert calls[0].startswith("http://127.0.0.1:")
    finally:
        httpd.shutdown()
        httpd.server_close()
