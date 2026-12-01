"""Tiny UI server (stdlib only): serves the built React app (dist/) at /, the original static page at /explorer/,
and reverse-proxies /api/* to the engine. Same-origin proxying means no CORS and no hard-coded API host."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ENGINE_URL = os.environ.get("ENGINE_URL", "http://engine:8000").rstrip("/")
PORT = int(os.environ.get("UI_PORT", "8080"))
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("UI_DIST", HERE / "dist"))
EXPLORER = HERE / "explorer"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def translate_path(self, path: str) -> str:
        p = path.split("?", 1)[0].split("#", 1)[0]
        if p == "/explorer":
            p = "/explorer/"
        if p.startswith("/explorer/"):
            rel = p[len("/explorer/") :] or "index.html"
            target = (EXPLORER / rel).resolve()
            return str(target) if str(target).startswith(str(EXPLORER)) else str(EXPLORER / "index.html")
        return super().translate_path(path)

    def end_headers(self):
        if not self.path.startswith("/api/") and not self.path.startswith("/assets/"):
            self.send_header("Cache-Control", "no-cache")  # index.html: always fetch the current build
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter logs: only proxy errors are printed
        pass

    def _proxy(self, method: str) -> None:
        url = ENGINE_URL + self.path[len("/api") :]
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method in ("POST", "DELETE") else None
        req = urllib.request.Request(
            url, data=body, method=method, headers={"Content-Type": self.headers.get("Content-Type", "application/json")}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                status, ctype, payload = r.status, r.headers.get("Content-Type", "application/json"), r.read()
        except urllib.error.HTTPError as e:
            status, ctype, payload = e.code, e.headers.get("Content-Type", "application/json"), e.read()
        except Exception as e:
            status, ctype, payload = 502, "application/json", f'{{"status":"engine unreachable","error":"{e}"}}'.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/healthz":
            payload = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path.startswith("/api/"):
            self._proxy("GET")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/"):
            self._proxy("POST")
        else:
            self.send_error(404)

    def do_DELETE(self):
        if self.path.startswith("/api/"):
            self._proxy("DELETE")
        else:
            self.send_error(404)


if __name__ == "__main__":
    print(f"UI on :{PORT} -> {ENGINE_URL}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
