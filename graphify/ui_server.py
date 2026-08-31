"""Local HTTP server for `graphify watch --ui`: serves graphify-out/ and
auto-reloads the browser tab when graph.html changes on disk. Stdlib only —
no dependency on the `mcp` extra or any third-party package.
"""
from __future__ import annotations

import http.server
import json
import threading
import webbrowser
from pathlib import Path

_POLL_INTERVAL_MS = 2500

_POLL_SCRIPT_TEMPLATE = """<script>
(function() {{
  var lastMtime = {mtime};
  setInterval(function() {{
    fetch('/status').then(function(r) {{ return r.json(); }}).then(function(data) {{
      if (data.mtime !== null && data.mtime !== lastMtime) {{
        location.reload();
      }}
    }}).catch(function() {{}});
  }}, {interval});
}})();
</script>
"""

_PLACEHOLDER_HTML = """<!doctype html>
<html><head><title>graphify</title></head>
<body><p>No visualization available yet &mdash; waiting for the first
rebuild (or re-run without --no-viz to enable graph.html generation).</p>
</body></html>
"""


def _graph_html_path(out_dir: Path) -> Path:
    return out_dir / "graph.html"


def render_status(out_dir: Path) -> bytes:
    """JSON body for GET /status: {"mtime": <float>} or {"mtime": null}
    when graph.html doesn't exist yet. Read fresh from disk every call —
    no caching, this is the whole point of the endpoint."""
    html_path = _graph_html_path(out_dir)
    mtime = html_path.stat().st_mtime if html_path.exists() else None
    return json.dumps({"mtime": mtime}).encode("utf-8")


def render_graph_html(out_dir: Path) -> bytes:
    """Body for GET / and GET /graph.html: graph.html with the poll script
    injected before </body>, or a placeholder page if graph.html doesn't
    exist yet. Never writes to disk — the file on disk is untouched."""
    html_path = _graph_html_path(out_dir)
    if not html_path.exists():
        script = _POLL_SCRIPT_TEMPLATE.format(mtime="null", interval=_POLL_INTERVAL_MS)
        return _PLACEHOLDER_HTML.replace("</body>", script + "</body>", 1).encode("utf-8")
    mtime = html_path.stat().st_mtime
    text = html_path.read_text(encoding="utf-8")
    script = _POLL_SCRIPT_TEMPLATE.format(mtime=json.dumps(mtime), interval=_POLL_INTERVAL_MS)
    if "</body>" in text:
        text = text.replace("</body>", script + "</body>", 1)
    else:
        text = text + script
    return text.encode("utf-8")


def _make_handler(out_dir: Path) -> type[http.server.SimpleHTTPRequestHandler]:
    class _UIRequestHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(out_dir), **kwargs)

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            pass  # watch already prints its own status lines; skip the per-request access log

        def _write(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/graph.html"):
                self._write(200, "text/html; charset=utf-8", render_graph_html(out_dir))
                return
            if self.path == "/status":
                self._write(200, "application/json", render_status(out_dir))
                return
            super().do_GET()

    return _UIRequestHandler


def serve_ui(
    out_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> http.server.ThreadingHTTPServer:
    """Start the UI server on a daemon thread and return it. The caller
    (graphify.watch.watch) keeps running its own loop on the main thread;
    the process exiting (Ctrl+C) kills the daemon thread automatically, so
    there is no explicit shutdown path in normal CLI use.

    Raises OSError if `port` is already bound — the caller must not swallow
    this (fail fast, per spec: Error handling).
    """
    handler_cls = _make_handler(out_dir)
    httpd = http.server.ThreadingHTTPServer((host, port), handler_cls)
    httpd.daemon_threads = True
    bound_host, bound_port = httpd.server_address[0], httpd.server_address[1]
    url = f"http://{bound_host}:{bound_port}/"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True, name="graphify-ui")
    thread.start()
    print(f"[graphify watch] UI available at {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    return httpd
