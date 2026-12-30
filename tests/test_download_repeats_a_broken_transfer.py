"""A download that breaks off half-way is asked for again; an error answer is not."""

from __future__ import annotations

import http.client
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from chimol.io import net

BODY = b"map" * 1000


@pytest.fixture
def server():
    """A server that sends *broken* half answers before a whole one."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the name http.server calls
            httpd.asked += 1
            if self.path == "/missing":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            whole = httpd.asked > httpd.broken
            self.wfile.write(BODY if whole else BODY[:100])

        def log_message(self, *_args):
            """Quiet."""

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.asked = httpd.broken = 0
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _url(server, path="/map"):
    return f"http://127.0.0.1:{server.server_port}{path}"


def test_a_broken_transfer_is_repeated(server):
    server.broken = net.ATTEMPTS - 1
    assert net.download(_url(server), timeout=10) == BODY
    assert server.asked == net.ATTEMPTS


def test_a_transfer_that_always_breaks_is_reported(server):
    server.broken = 100
    with pytest.raises(http.client.IncompleteRead):
        net.download(_url(server), timeout=10)
    assert server.asked == net.ATTEMPTS


def test_an_error_answer_is_not_repeated(server):
    with pytest.raises(urllib.error.HTTPError):
        net.download(_url(server, "/missing"), timeout=10)
    assert server.asked == 1
