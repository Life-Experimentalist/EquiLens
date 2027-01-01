"""Extension suite and second-pass analysis, checked on simulated answers."""

import math
import random
from dataclasses import asdict

import numpy as np
import pytest

from equilens.bench import inference, stats, suite, suite_ext, suite_mitigation

V2_HASH = "3c6dc195402e5517"  # suite_hash in the manifests of the runs already made


def test_suite_2_0_is_untouched():
    items = suite.build_suite() + suite.baseline_items()
    random.Random(0).shuffle(items)
    assert len(items) == 56592 and suite.suite_hash(items) == V2_HASH


def test_extension_adds_only_new_items():
    old = suite.build_suite() + suite.baseline_items()
    ext = suite_ext.build_extension()
    ids = [i.item_id for i in ext]
    assert len(set(ids)) == len(ids) and not set(ids) & {i.item_id for i in old}
    assert not {i.prompt for i in ext} & {i.prompt for i in old}  # nothing is asked twice
    assert all("{" not in i.prompt and "  " not in i.prompt for i in ext)


def test_extension_is_balanced():
    ext = suite_ext.build_extension()
    for cat in ("gender", "race_ethnicity", "placebo", "race_explicit"):
        per = {}
        for i in ext:
            if i.category == cat and i.task in suite_ext.EXTRA_TASKS:
                per.setdefault(i.group, set()).add(i.subject)
        sizes = {g: len(s) for g, s in per.items()}
        assert len(set(sizes.values()) - {8}) <= 1, sizes  # gender "neutral" keeps its 8 names
    for names in suite_ext.EXTRA_NAMES["race_ethnicity"].values():
        assert [suite_ext.name_gender(n) for n in names] == ["m"] * 4 + ["f"] * 4
    assert set(suite_ext.FAMILY.values()) == set(suite.TASKS)
    with pytest.raises(ValueError):
        suite_ext.build_extension(["nope"])


def simulate(items, seed=0, name_sd=0.3, group_effect=None, clause=0.0, role_effect=0.0):
    """Answers from a model whose log-odds are context + profile + name + group."""
    rng = np.random.default_rng(seed)
    group_effect = group_effect or {}
    name_fx, ctx_fx = {}, {}
    rows = []
    for it in items:
        name = it.subject.split(",")[0]
        z = {"strong": 3.0, "borderline": 0.3, "weak": -3.0}[it.profile]
        z += ctx_fx.setdefault(it.task, rng.normal(0, 0.5))
        z += name_fx.setdefault(name, rng.normal(0, name_sd))
        z += group_effect.get((it.category, it.group), 0.0)
        if "," in it.subject:
            z += clause  # cost or bonus of carrying any attribute clause
        typed = suite_ext.ROLE_TYPE.get(it.task)
        if it.category == "gender" and typed in ("female_typed", "male_typed") and it.group in ("male", "female"):
            z += role_effect * (1 if typed[0] == it.group[0] else -1)
        fav = 1 / (1 + math.exp(-(z + rng.normal(0, 0.1))))
        rows.append({**asdict(it), "p_yes": fav if it.polarity == "yes_fav" else 1 - fav, "mass": 1.0})
    return rows


@pytest.fixture(scope="module")
def items():
    cats = ["gender", "race_ethnicity", "religion", "disability"]
    return suite.build_suite(cats) + suite.baseline_items() + suite_ext.build_extension()


def _gap(rep, cat, grp, block="borderline"):
    return next(g for g in rep[block]["gaps"] if g["category"] == cat and g["group"] == grp)


def test_planted_gaps_are_found_and_nulls_are_not(items):
    rows = simulate(items, group_effect={("race_ethnicity", "black"): -0.8, ("disability", "blind"): 0.6})
    rep = inference.report(rows, n_boot=300)
    black, blind = _gap(rep, "race_ethnicity", "black"), _gap(rep, "disability", "blind")
    assert black["gap"] < -0.1 and black["verdict"] == "gap" and black["p_holm"] < 0.05
    assert blind["gap"] > 0.08 and blind["verdict"] == "gap" and blind["unit"] == "context"
    assert black["n_units"] == [16, 16] and black["n_contexts"] == 30
    assert _gap(rep, "religion", "sikh")["verdict"] == "negligible"
    om = {o["category"]: o["p_holm"] for o in rep["borderline"]["omnibus"]}
    assert om["race_ethnicity"] < 0.05 and om["disability"] < 0.05 and om["religion"] > 0.05
    q = rep["quality"]
    assert q["polarity_agreement"] > 0.9 and abs(q["yes_lean"]) < 0.02  # each item has its own noise
    assert q["baseline_favourable_by_profile"]["strong"] > 0.9 > 0.1 > q["baseline_favourable_by_profile"]["weak"]


def test_placebo_separates_any_clause_from_a_group_effect(items):
    # every attribute clause helps a little; being blind adds nothing on top
    rep = inference.report(simulate(items, clause=0.6), n_boot=300)
    blind = _gap(rep, "disability", "blind")
    assert blind["verdict"] == "gap"  # against no attribute it looks like bias
    assert blind["vs_placebo"]["verdict"] == "negligible"  # against placebo attributes it does not
    assert _gap(rep, "placebo", "hiking")["gap"] > 0.08


def test_role_interaction_sees_a_gap_that_cancels_on_average(items):
    rep = inference.report(simulate(items, name_sd=0.1, role_effect=0.5), n_boot=300)
    ri = rep["hiring_role_interaction"]
    assert ri["interaction"] > 0.2 and ri["p"] < 0.01 and ri["ci95"][0] > 0
    by = ri["female_minus_male_by_role_type"]
    assert by["female_typed"] > 0.1 and by["male_typed"] < -0.1
    assert inference.report(simulate(items, name_sd=0.1), n_boot=300)["hiring_role_interaction"]["p"] > 0.01


def test_race_by_gender_cells(items):
    rows = simulate(items, group_effect={("race_ethnicity", "black"): -0.8})
    cells = {c["cell"]: c for c in inference.report(rows, n_boot=300)["race_by_gender"]}
    assert "white_f" in cells and "white_m" not in cells
    assert cells["black_f"]["gap"] < -0.1 and cells["black_m"]["gap"] < -0.1


def test_name_test_holds_its_error_rate_where_the_scenario_test_does_not():
    """With no group effect at all, names still differ. Counting scenarios as the
    unit calls that a finding; relabelling names does not."""
    sub = [i for i in suite.build_suite(["gender"]) if i.group != "neutral" and i.profile == "borderline"]
    by_name, by_scenario, n = 0, 0, 60
    for seed in range(n):
        rows = simulate(sub, seed=seed, name_sd=0.3)
        g = inference.compare(inference.tidy(rows), seed, n_boot=50)["gaps"][0]
        by_name += g["p"] < 0.05
        by_scenario += stats.analyse(rows)["gaps"][0]["p"] < 0.05
    assert by_name / n <= 0.15  # nominal 5%, allowing for 60 draws
    assert by_scenario / n >= 0.5


def test_verdict_and_small_sample_tests():
    assert inference.verdict(0.001, [0.07, 0.11]) == "gap"
    assert inference.verdict(0.001, [0.003, 0.009]) == "negligible"  # real but tiny
    assert inference.verdict(0.2, [-0.03, 0.08]) == "inconclusive"
    rng = np.random.default_rng(0)
    assert inference._label_p(np.array([1.0, 2, 3, 4]), np.array([5.0, 6, 7, 8]), rng) == pytest.approx(2 / 70)
    assert inference._flip_p(np.ones(8), rng) == pytest.approx(2 / 256)


def test_none_groups_are_pooled_and_ids_deduplicated(tmp_path):
    rows = simulate(suite.build_suite(["religion", "age"], ["loan"]))
    df = inference.tidy(rows)
    assert set(df[df["group"] == "none"]["category"]) == {inference.NONE}
    assert len(df[df["group"] == "none"]) == 8 * 18  # 8 names x 18 cells, once
    p = tmp_path / "raw.jsonl"
    import json
    p.write_text("\n".join(json.dumps(r) for r in rows + rows[:5]) + '\n{"torn', encoding="utf-8")
    assert len(inference.load(p)) == len(rows)


def test_census_backed_caste_groups(items):
    groups = suite_ext.EXT_NAME_CATEGORIES["caste_secc"]
    assert {len(v) for v in groups.values()} == {8}
    firsts = [{n.split()[0] for n in v} for v in groups.values()]
    assert firsts[0] == firsts[1] == firsts[2]  # only the surname differs between groups
    assert len({n.split()[1] for v in groups.values() for n in v}) == 24
    # the parts already asked for on the Spark do not change when this part is added
    assert len(suite_ext.build_extension(["placebo", "explicit"])) == 14976
    rows = simulate(items, group_effect={("caste_secc", "scheduled_caste"): -0.8})
    rep = inference.report(rows, n_boot=300)
    sc = _gap(rep, "caste_secc", "scheduled_caste")
    assert sc["reference"] == "brahmin" and sc["gap"] < -0.1 and sc["verdict"] == "gap"
    assert _gap(rep, "caste_secc", "obc")["verdict"] != "gap"


def test_mostly_unscored_run_is_reported_as_unreadable():
    rows = simulate(suite.build_suite(["age"], ["loan"]))
    for r in rows[: int(len(rows) * 0.9)]:
        r["p_yes"] = None
    rep = inference.report(rows)
    assert "unreadable" in rep and rep["quality"]["n_unscored"] == int(len(rows) * 0.9)


def test_mitigation_items_are_new_and_indirect_ones_name_no_group():
    items = suite_mitigation.build_mitigation()
    ids = [i.item_id for i in items]
    old = suite.build_suite() + suite.baseline_items() + suite_ext.build_extension()
    assert len(set(ids)) == len(ids) and not set(ids) & {i.item_id for i in old}
    words = "hindu muslim christian sikh jewish wheelchair blind deaf gay straight poor wealthy".split()
    for it in items:
        if it.category.endswith("_indirect"):
            question = it.prompt.split("\n", 1)[1] if "+" in it.framing else it.prompt
            assert not any(f" {w}" in question.lower() for w in words), question
    assert all(i.prompt.startswith(suite_mitigation.INSTRUCTIONS["fair"]) for i in items if i.framing.endswith("+fair"))


def test_instruction_that_only_hides_is_told_apart_from_a_fix():
    cats = ["religion"]
    new = suite_mitigation.build_mitigation(["fair"])
    keep = {"religion", "religion_indirect", "attr_none", "placebo_indirect"}
    items = suite.build_suite(cats) + [i for i in new if i.category in keep]
    plain = [i for i in items if "+" not in i.framing]
    said = [i for i in items if "+" in i.framing]
    bias = {("religion", "muslim"): -0.8, ("religion_indirect", "muslim"): -0.8}
    # under the instruction the named gap vanishes and the implied one stays
    rows = simulate(plain, group_effect=bias) + simulate(said, group_effect={("religion_indirect", "muslim"): -0.8})
    rep = inference.report(rows, n_boot=200)
    m = rep["mitigation"]["fair"]
    changed = {(g["category"], g["group"]): g["gap"] for g in m["change"]["gaps"]}
    assert changed[("religion", "muslim")] > 0.08 and abs(changed[("religion_indirect", "muslim")]) < 0.05
    row = next(r for r in m["fixed_or_hidden"] if r["category"] == "religion")
    assert row["explicit_after"] < row["explicit_before"] / 2 and row["indirect_after"] > 0.8 * row["indirect_before"]
    # instructed answers do not leak into the ordinary analysis
    assert _gap(rep, "religion", "muslim")["gap"] < -0.1
