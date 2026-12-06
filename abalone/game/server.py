"""Abalone web server — serves the HTML UI and JSON API."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import unquote, urlsplit

from .session import GameSession

session = GameSession()
session_lock = Lock()

PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR = os.path.join(PACKAGE_DIR, "static")
STATIC_DIR_REAL = os.path.realpath(STATIC_DIR)
STATIC_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class Handler(BaseHTTPRequestHandler):
    """HTTP handler for static assets and the game JSON API."""

    def do_GET(self):
        """Serve static frontend files and `/api/state`."""
        try:
            path = unquote(urlsplit(self.path).path)
        except ValueError:
            self.send_error(404)
            return
        if path == "/api/state":
            with session_lock:
                self._json_response(session.state_json())
            return

        relative_path = "index.html" if path == "/" else path.lstrip("/")
        try:
            target = os.path.realpath(os.path.join(STATIC_DIR_REAL, relative_path))
            inside_static = os.path.commonpath([STATIC_DIR_REAL, target]) == STATIC_DIR_REAL
        except (OSError, ValueError):
            self.send_error(404)
            return
        if not inside_static or not os.path.isfile(target):
            self.send_error(404)
            return
        self._serve_file(target)

    def do_POST(self):
        """Handle JSON API mutations such as moves, reset, and config."""
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length)) if length else {}
        except json.JSONDecodeError:
            self._json_response({"error": "Invalid JSON payload"})
            return

        # Keep mutations of the shared Python session serialized while files load in parallel.
        with session_lock:
            if self.path == "/api/move":
                self._json_response(session.apply_human_move(body))
            elif self.path == "/api/agent-move":
                self._json_response(session.apply_agent_move())
            elif self.path == "/api/undo":
                self._json_response(session.undo())
            elif self.path == "/api/reset":
                self._json_response(session.reset())
            elif self.path == "/api/pause":
                self._json_response(session.toggle_pause())
            elif self.path == "/api/resign":
                self._json_response(session.resign())
            elif self.path == "/api/config":
                self._json_response(session.configure(body))
            else:
                self.send_error(404)

    def _send_isolation_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")

    def _json_response(self, data):
        """Return a JSON response payload with status 200."""
        payload = json.dumps(data).encode()
        self.send_response(200)
        self._send_isolation_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(payload))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_file(self, path: str):
        """Serve a static file from the packaged `static/` directory."""
        try:
            with open(path, "rb") as file:
                data = file.read()
        except OSError:
            self.send_error(404)
            return

        self.send_response(200)
        self._send_isolation_headers()
        self.send_header("Cache-Control", "no-cache")
        mime = STATIC_MIME_TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", len(data))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        """Suppress default request logs to keep terminal output clean."""
        pass


def run(port: int = 9000):
    """Run the local HTTP server and open the web UI in a browser."""
    import socket
    import webbrowser

    # Probe the requested port and nearby candidates until one is available.
    for p in [port] + list(range(port + 1, port + 20)):
        try:
            sock = socket.socket()
            sock.bind(("", p))
            sock.close()
            port = p
            break
        except OSError:
            continue

    server = ThreadingHTTPServer(("", port), Handler)
    url = f"http://localhost:{port}"
    print(f"Abalone running at  {url}")
    webbrowser.open(url)
    server.serve_forever()
