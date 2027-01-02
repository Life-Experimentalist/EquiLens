from __future__ import annotations

import argparse
import os
import time
import webbrowser
from pathlib import Path

from . import health as health_mod
from . import live as live_mod
from .html import build
from .mcp import serve
from .scan import scan, summarize


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="equilens-dash", description="Static dashboard + MCP server for EquiLens runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write dashboard.html from a results folder")
    b.add_argument("root", nargs="?", default="results")
    b.add_argument("-o", "--out")
    b.add_argument("--watch", type=int, metavar="SECS", help="rebuild every SECS seconds")
    b.add_argument("--open", action="store_true", help="open in the default browser")
    b.add_argument("--refresh", type=int, default=30, help="page auto-reload seconds (0 = off)")
    b.add_argument("--beszel", metavar="URL", help="link to your Beszel hub")
    s = sub.add_parser("status", help="print a text summary")
    s.add_argument("root", nargs="?", default="results")
    h = sub.add_parser("health", help="write health.json for this machine")
    h.add_argument("root", nargs="?", default="results")
    h.add_argument("--loop", type=int, metavar="SECS")
    lv = sub.add_parser("live", help="write live.json every few seconds")
    lv.add_argument("root", nargs="?", default="results")
    lv.add_argument("-o", "--out", default="web/live.json")
    lv.add_argument("--loop", type=int, default=4, metavar="SECS")
    m = sub.add_parser("mcp", help="run the MCP server on stdio")
    m.add_argument("--root", default="results")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.beszel:
            os.environ["EQUILENS_BESZEL_URL"] = a.beszel
        out = build(a.root, a.out, a.refresh)
        print(out)
        if a.open:
            webbrowser.open(Path(out).resolve().as_uri())
        while a.watch:
            time.sleep(a.watch)
            build(a.root, a.out, a.refresh)
    elif a.cmd == "status":
        print(summarize(scan(a.root, record=False)))
    elif a.cmd == "health":
        while True:
            health_mod.write(a.root)
            if not a.loop:
                break
            time.sleep(a.loop)
    elif a.cmd == "live":
        live_mod.loop(a.root, a.out, a.loop)
    elif a.cmd == "mcp":
        serve(a.root)


if __name__ == "__main__":
    main()
