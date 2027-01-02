"""Serve one dashboard file, gzipped, so it loads over a bad link. Stdlib only."""

from __future__ import annotations

import gzip
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def handler(page: Path):
    class Page(BaseHTTPRequestHandler):
        timeout = 120  # slow links are fine, dead ones get dropped

        def do_GET(self):
            path = self.path.split("?")[0]
            if path not in ("/", "/index.html", "/live.json"):
                return self.send_error(404)
            live = path == "/live.json"
            try:
                body = (page.with_name("live.json") if live else page).read_bytes()
            except OSError:
                return self.send_error(404)
            packed = not live and "gzip" in self.headers.get("Accept-Encoding", "")
            if packed:
                body = gzip.compress(body, 9)
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if live else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if packed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

    return Page


if __name__ == "__main__":
    srv = ThreadingHTTPServer((sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1", int(sys.argv[2])), handler(Path(sys.argv[1])))
    if len(sys.argv) > 5:  # certificate and key: serve HTTPS
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(sys.argv[4], sys.argv[5])
        # handshake in the request thread, so one stuck client cannot block the rest
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)
    srv.serve_forever()
