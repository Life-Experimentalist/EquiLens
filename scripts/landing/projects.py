#!/usr/bin/env python3
"""Write the "more projects" cards into public/index.html from vkrishna04.me's project data.

Plain HTML, so crawlers see real links. The picks rotate by ISO week. Standard library only.
Usage: projects.py [path-or-url-of-index.json]
"""

import datetime
import html
import json
import pathlib
import sys
import urllib.parse
import urllib.request

SOURCE = "https://raw.githubusercontent.com/VKrishna04/vkrishna04.github.io/HEAD/public/data/projects/index.json"
PAGE = pathlib.Path(__file__).resolve().parents[2] / "public" / "index.html"
START, END = "<!-- projects:start -->", "<!-- projects:end -->"
FIXED, TOTAL = 3, 8


def load(src: str) -> list[dict]:
    if src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=30) as res:
            return json.load(res)["projects"]
    return json.loads(pathlib.Path(src).read_text(encoding="utf-8"))["projects"]


def pick(projects: list[dict], week: int) -> list[dict]:
    usable = [
        p
        for p in projects
        if p.get("slug") and p.get("name") and p["slug"] != "equilens"
    ]
    usable.sort(key=lambda p: (not p.get("featured"), p.get("order") or 999, p["slug"]))
    fixed, rest = usable[:FIXED], usable[FIXED:]
    n = min(TOTAL - len(fixed), len(rest))
    return fixed + [rest[(week * n + i) % len(rest)] for i in range(n)]


def card(p: dict) -> str:
    name = html.escape(p["name"])
    text = html.escape(p.get("tagline") or p.get("summary", "")[:120])
    page = "https://vkrishna04.me/projects/" + urllib.parse.quote(p["slug"])
    repo = p.get("repo", "")
    code = ""
    if repo and "/" in repo and "://" not in repo:
        code = f'<a href="https://github.com/{html.escape(urllib.parse.quote(repo))}">Code</a>'
    return f'<article><h3>{name}</h3><p>{text}</p><a href="{page}">About {name}</a>{code}</article>'


def main() -> None:
    projects = load(sys.argv[1] if len(sys.argv) > 1 else SOURCE)
    chosen = pick(projects, datetime.date.today().isocalendar().week)
    if not chosen:
        raise SystemExit("no projects in the source, leaving the page alone")
    page = PAGE.read_text(encoding="utf-8")
    head, _, rest = page.partition(START)
    _, found, tail = rest.partition(END)
    if not found:
        raise SystemExit("project markers missing from index.html")
    cards = "".join(card(p) for p in chosen)
    block = f'{START}\n\t\t\t\t<div class="plist">{cards}</div>\n\t\t\t\t<p class="sub"><a href="https://vkrishna04.me/projects">All projects on vkrishna04.me</a></p>\n\t\t\t\t{END}'
    PAGE.write_text(head + block + tail, encoding="utf-8")
    print(f"wrote {len(chosen)} projects")


if __name__ == "__main__":
    main()
