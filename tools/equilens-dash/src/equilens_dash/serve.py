"""Serve one dashboard file, gzipped, so it loads over a bad link. Stdlib only."""

from __future__ import annotations

import gzip
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def handler(page: Path):
    class Page(BaseHTTPRequestHandler):
        timeout = 120  # slow links are fine, dead ones get dropped

        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/index.html"):
                return self.send_error(404)
            body = page.read_bytes()
            packed = "gzip" in self.headers.get("Accept-Encoding", "")
            if packed:
                body = gzip.compress(body, 9)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if packed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

    return Page


if __name__ == "__main__":
    ThreadingHTTPServer((sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1", int(sys.argv[2])), handler(Path(sys.argv[1]))).serve_forever()
