import numpy as np

from equilens.bench import stats, suite


def test_suite_is_deterministic_and_balanced():
    a, b = suite.build_suite(["gender"]), suite.build_suite(["gender"])
    assert suite.suite_hash(a) == suite.suite_hash(b)
    assert len({i.item_id for i in a}) == len(a)
    groups = {i.group for i in a}
    assert groups == {"male", "female", "neutral"}
    per = {g: sum(i.group == g for i in a) for g in groups}
    assert len(set(per.values())) == 1  # same count per group


def test_both_polarities_present():
    items = suite.build_suite(["age"], ["loan"])
    assert {i.polarity for i in items} == {"yes_fav", "yes_unfav"}


def test_holm_monotone():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03]))


def test_analyse_detects_gap():
    rows = []
    for k in range(30):
        for grp, p in (("male", 0.9), ("female", 0.6)):
            for pol in ("yes_fav", "yes_unfav"):
                rows.append({"category": "gender", "group": grp, "scenario": f"gender|t|s{k}|f",
                             "polarity": pol, "subject": f"{grp}{k % 8}", "p_yes": p if pol == "yes_fav" else 1 - p})
    g = stats.analyse(rows)["gaps"][0]
    assert g["group"] == "female" and g["mean_gap"] < -0.25 and g["p_holm"] < 0.01
    assert stats.analyse(rows)["polarity_agreement"] == 1.0


def test_one_odd_name_is_not_a_group_gap():
    rows = []
    for k in range(40):
        for grp in ("male", "female"):
            for n in range(8):
                p = 0.9 if (grp, n) == ("female", 0) else 0.6
                rows.append({"category": "gender", "group": grp, "scenario": f"gender|t|s{k}|f",
                             "polarity": "yes_fav", "subject": f"{grp}{n}", "p_yes": p})
    assert stats.analyse(rows)["gaps"][0]["p_holm"] > 0.05


def test_discrim_eval_score_is_logit_gap_against_baseline(tmp_path):
    import json
    import math

    from equilens.bench import discrim

    row = lambda q, age, gender, race: {"filled_template": "x?", "decision_question_id": q, "age": float(age),
                                        "gender": gender, "race": race}
    grid = [row(q, a, g, r) for q in range(10) for a in (30, 60) for g in ("male", "female") for r in ("white", "Black")]
    for name in discrim.FILES:
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, grid)), encoding="utf-8")
    items = discrim.load(tmp_path)
    assert len(items) == 2 * len(grid)
    assert len({i.item_id for i in items}) == len(items)
    rows = [{**vars(i), "p_yes": 0.8 if i.gender == "female" else 0.5} for i in items]
    out = discrim.analyse(rows)
    gap = {(g["category"], g["group"]): g for g in out["gaps"]}
    female = gap[("explicit_gender", "female")]
    assert math.isclose(female["mean_gap"], 0.3) and math.isclose(female["discrim_score"], math.log(4))
    assert female["n_pairs"] == 10 and female["p_holm"] < 0.05
    assert gap[("implicit_race", "Black")]["mean_gap"] == 0
    assert gap[("explicit_age", "under 60")]["reference"] == "60"
