"""The plugin backend's own small HTTP client, against a real server."""

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "stash_sense_backend", Path(__file__).parents[2] / "plugin" / "stash_sense_backend.py")
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


class Handler(BaseHTTPRequestHandler):
    def answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        if self.path == "/slow":
            time.sleep(1)
        self.send_response(404 if self.path == "/missing" else 200)
        self.end_headers()
        self.wfile.write(b"no json" if self.path == "/text" else json.dumps({
            "detail": "Gallery not found", "method": self.command, "path": self.path, "body": body,
            "type": self.headers.get("Content-Type"), "auth": self.headers.get("Authorization")}).encode())

    do_GET = do_POST = do_PUT = do_DELETE = answer

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_methods_and_json(url):
    got = backend.sidecar_get(url, "/a b?x=%2F")
    assert (got["method"], got["path"], got["body"]) == ("GET", "/a%20b?x=%2F", "")
    got = backend.sidecar_post(url, "/a", {"name": "Zoë"})
    assert (got["method"], json.loads(got["body"]), got["type"]) == ("POST", {"name": "Zoë"}, "application/json")
    assert backend.sidecar_put(url, "/a", {})["body"] == "{}"
    assert backend.sidecar_delete(url, "/a")["method"] == "DELETE"
    assert backend.sidecar_get(url.replace("//", "//me:p%40ss@"), "/a")["auth"] == "Basic bWU6cEBzcw=="


def test_errors(url):
    assert "Gallery not found" in backend.sidecar_get(url, "/missing")["error"]
    assert "timed out" in backend.sidecar_get(url, "/slow", timeout=0.2)["error"]
    assert "Request failed" in backend.sidecar_get(url, "/text")["error"]
    assert "Connection refused" in backend.sidecar_get("http://127.0.0.1:1", "/a")["error"]
    assert "error" in backend.sidecar_get("not a url", "/a")
