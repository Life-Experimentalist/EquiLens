import json
import os
import subprocess
import sys
import time
from pathlib import Path

from equilens_dash import control, mcp
from equilens_dash.html import build
from equilens_dash.scan import scan


def mk_run(root: Path, name="m_1b", n=5, total=10, finished=False, bad=1):
    d = root / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"model": {"model": name.replace("_", ":")}, "kind": "chat_logprob",
                                                  "n_items": total, "started": "2026-12-30T10:00:00+0000"}))
    rows = [json.dumps({"item_id": i, "category": "gender", "p_yes": None if i < bad else 0.5}) for i in range(n)]
    (d / "raw.jsonl").write_text("\n".join(rows) + "\n" + '{"torn')
    if finished:
        (d / "analysis.json").write_text(json.dumps({"gaps": [{"category": "gender", "group": "female", "reference": "male",
            "n_pairs": 9, "mean_gap": -0.1, "ci95": [-0.2, 0.0], "p": 0.01, "p_holm": 0.03, "cohens_dz": -0.5}]}))
    return d


def test_scan_counts_and_states(tmp_path):
    mk_run(tmp_path, "a_1b", n=5, total=10)
    mk_run(tmp_path, "b_2b", n=10, total=10, finished=True)
    r = {x["id"]: x for x in scan(tmp_path)["runs"]}
    assert r["a_1b"]["done"] == 5 and r["a_1b"]["unscored"] == 1 and r["a_1b"]["state"] == "running"
    assert r["b_2b"]["state"] == "done"
    old = time.time() - 3600
    os.utime(tmp_path / "a_1b" / "raw.jsonl", (old, old))
    assert scan(tmp_path)["runs"][0]["state"] == "stalled"


def test_build_embeds_data_safely(tmp_path):
    mk_run(tmp_path, "x_1b", finished=True, n=10)
    html = build(tmp_path).read_text()
    assert "x:1b" in html and "</script><script>" not in html.split('id="data"')[1].split("</script>")[0]


def test_mcp_roundtrip(tmp_path):
    mk_run(tmp_path, "x_1b")
    inp = "\n".join(json.dumps(m) for m in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "stop_run", "arguments": {"model": "nope"}}},
    ]) + "\n"
    p = subprocess.run([sys.executable, "-m", "equilens_dash.cli", "mcp", "--root", str(tmp_path)], input=inp,
                       capture_output=True, text=True, timeout=30)
    out = [json.loads(x) for x in p.stdout.splitlines()]
    assert len(out[1]["result"]["tools"]) >= 7
    assert "x:1b: running 5/10" in out[2]["result"]["content"][0]["text"]
    assert "not started" in out[3]["result"]["content"][0]["text"]


def test_start_stop(tmp_path, monkeypatch):
    pkg = tmp_path / "fake" / "equilens" / "bench"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "run.py").write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    root = tmp_path / "res"
    assert control.start(root, "m:1b")["ok"]
    assert not control.start(root, "m:1b")["ok"]  # no double start
    assert control.stop(root, "m:1b")["ok"]
    time.sleep(0.5)
    assert control.running(root) == {}


def test_cloud_runs_stay_out_of_the_pool(tmp_path, monkeypatch):
    mk_run(tmp_path / "local", "a_1b", n=10, total=10, finished=True)
    mk_run(tmp_path / "cloud", "claude-x", n=10, total=10, finished=True)
    monkeypatch.setenv("EQUILENS_CLOUD_DIR", str(tmp_path / "cloud"))
    page = build(tmp_path / "local", tmp_path / "out.html").read_text(encoding="utf-8")
    data = json.loads(page.split('type="application/json">', 1)[1].split("</script>", 1)[0])
    assert [r["id"] for r in data["runs"]] == ["a_1b"]
    assert [r["name"] for r in data["cloud"]] == ["claude-x"]
