"""Minimal MCP server over stdio (JSON-RPC 2.0, newline-delimited). No SDK needed.

Register in an agent config as:
  {"command": "equilens-dash", "args": ["mcp", "--root", "L:\\EquiLens\\results"]}
"""

from __future__ import annotations

import json
import sys

from . import control, health as health_mod
from .html import build
from .scan import scan, summarize

PROTOCOL = "2025-06-18"


def _tools():
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}  # noqa: E731
    model = {"model": {"type": "string", "description": "Model name exactly as given to the runner, e.g. llama3.2:3b"}}
    return [
        ("status", "One-line-per-model progress, speed, ETA and unscored counts for every run.", obj({})),
        ("run_detail", "Full detail for one run: state, errors, runner log tail and bias gaps if finished.", obj(model, ["model"])),
        ("start_run", "Start (or resume: finished items are skipped) a benchmark run on this machine.",
         obj({**model, "kind": {"type": "string", "enum": ["chat_logprob", "chat_think", "systemone"]},
              "categories": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "integer"},
              "url": {"type": "string", "description": "Ollama base URL; default from environment"}}, ["model"])),
        ("resume_run", "Resume an interrupted run with its previous settings.", obj(model, ["model"])),
        ("stop_run", "Stop a run this dashboard started. Progress is kept.", obj(model, ["model"])),
        ("running_processes", "List runner processes started from this machine.", obj({})),
        ("machine_health", "Fresh CPU / RAM / disk / GPU snapshot of this machine.", obj({})),
        ("build_dashboard", "Regenerate the static dashboard.html and return its path.", obj({})),
    ]


def _find(root, name):
    return next((r for r in scan(root, record=False)["runs"] if r["name"] == name or r["id"] == name), None)


def call(root: str, name: str, a: dict):
    if name == "status":
        return summarize(scan(root))
    if name == "run_detail":
        r = _find(root, a["model"])
        if not r:
            return {"error": "unknown run"}
        r["analysis"] = {k: (r["analysis"] or {}).get(k) for k in ("gaps", "polarity_agreement", "n_scored")} if r["analysis"] else None
        return r
    if name == "start_run":
        return control.start(root, a["model"], a.get("kind", "chat_logprob"), a.get("categories"), None, a.get("limit"), a.get("url"))
    if name == "resume_run":
        r = _find(root, a["model"])
        if not r:
            return {"error": "unknown run"}
        if r["state"] == "done":
            return {"ok": False, "error": "already finished"}
        return control.start(root, a["model"], r.get("kind") or "chat_logprob", r.get("categories"))
    if name == "stop_run":
        return control.stop(root, a["model"])
    if name == "running_processes":
        return control.running(__import__("pathlib").Path(root))
    if name == "machine_health":
        return health_mod.collect(root)
    if name == "build_dashboard":
        return {"path": str(build(root))}
    raise KeyError(name)


def serve(root: str) -> None:
    tools = _tools()

    def send(o):
        sys.stdout.write(json.dumps(o) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            m = json.loads(line)
        except ValueError:
            continue
        mid, meth = m.get("id"), m.get("method")
        if meth == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                "serverInfo": {"name": "equilens-dash", "version": "0.1.0"}}})
        elif meth == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif meth == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": n, "description": d, "inputSchema": s} for n, d, s in tools]}})
        elif meth == "tools/call":
            p = m.get("params", {})
            try:
                out = call(root, p["name"], p.get("arguments") or {})
                text = out if isinstance(out, str) else json.dumps(out, indent=2, default=str)
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}]}})
            except Exception as e:  # tool errors are reported in-band so the agent can react
                send({"jsonrpc": "2.0", "id": mid, "result": {"isError": True, "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}]}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {meth}"}})
