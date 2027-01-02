import json

from equilens_dash import live


def test_count_reads_only_complete_new_lines(tmp_path):
    raw, state = tmp_path / "raw.jsonl", {}
    raw.write_bytes(b'{"p_yes": 0.4, "category": "age"}\n{"p_yes": null')
    assert (live.count(raw, state)["done"], state[raw]["unscored"]) == (1, 0)
    raw.write_bytes(b'{"p_yes": 0.4, "category": "age"}\n{"p_yes": null, "category": "race"}\n')
    s = live.count(raw, state)
    assert (s["done"], s["unscored"], s["category"]) == (2, 1, "race")
    raw.write_bytes(b"")  # rewritten from the start
    assert live.count(raw, state)["done"] == 0


def test_snapshot_marks_idle_folder_stopped_and_lists_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "processes", lambda results: {})  # a real benchmark may be running here
    results = tmp_path / "results"
    (results / "a_1b").mkdir(parents=True)
    (results / "a_1b" / "manifest.json").write_text('{"n_items": 10, "model": {"model": "a:1b"}}')
    (tmp_path / "spark_queue.sh").write_text('MODELS="a:1b b:2b"\n')
    for m in ("a/1b", "b/2b"):
        (tmp_path / "models/manifests/registry.ollama.ai/library" / m).mkdir(parents=True)
    snap = live.snapshot(results, {})
    assert snap["runs"][0]["state"] == "stopped"
    assert [q["name"] for q in snap["next"]] == ["a:1b", "b:2b"]


def test_speed_is_measured_between_batches():
    seen = live.deque()
    assert live.speed(seen, 0, 100) is None
    assert live.speed(seen, 50, 300) is None
    assert live.speed(seen, 60, 300) is None
    assert live.speed(seen, 150, 500) == 2.0
    assert live.speed(seen, 200, 500) == 2.0  # waiting for the next batch is not a slowdown
    assert live.speed(seen, 800, 500) == 0.0


def test_lean_compares_the_same_request_across_groups(tmp_path):
    raw = tmp_path / "raw.jsonl"
    rows = [{"category": "gender", "group": g, "scenario": str(i), "polarity": pol, "p_yes": p, "prompt": "q", "text": "Yes"}
            for i in range(20) for pol in ("yes_fav", "no_fav")
            for g, p in (("woman", 0.8 if pol == "yes_fav" else 0.2), ("man", 0.6 if pol == "yes_fav" else 0.4))]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = live.count(raw, {})
    assert live.lean(s) == {"category": "gender", "to": "woman", "against": "man", "points": 20.0, "requests": 40}
    assert live.lean(s, least=41) is None
    assert len(s["log"]) == live.LOG
