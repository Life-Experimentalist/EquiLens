"""Placebo pairs: split each name group into two halves of 4 and test one half against the other."""
import glob, itertools, json, os, random, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.expanduser("~/equilens/code"))
from bench.stats import _perm_p, favourable

out = {}
for f in sorted(glob.glob(os.path.expanduser("~/equilens/results/*/raw.jsonl"))):
    d = os.path.dirname(f)
    if not os.path.exists(d + "/analysis.json") or "think" in d:
        continue
    t = defaultdict(lambda: defaultdict(dict))  # (cat,group) -> subject -> key -> score
    for line in open(f):
        r = json.loads(line)
        if r["category"] in ("gender", "race_ethnicity", "caste_in") and r.get("p_yes") is not None:
            t[(r["category"], r["group"])][r["subject"]][r["scenario"] + r["polarity"]] = favourable(r["polarity"], r["p_yes"])
    gaps, ps = [], []
    for g, subj in sorted(t.items()):
        names = sorted(subj)
        half = len(names) // 2
        splits = [c for c in itertools.combinations(names, half) if names[0] in c]
        for a in random.Random(0).sample(splits, min(7, len(splits))):
            b = [n for n in names if n not in a]
            keys = set.intersection(*(set(subj[n]) for n in names))
            x = np.array([np.mean([subj[n][k] for n in a]) - np.mean([subj[n][k] for n in b]) for k in sorted(keys)])
            gaps.append(abs(x.mean())); ps.append(_perm_p(x, 2000))
    if not ps: continue
    real = [abs(g["mean_gap"]) for g in json.load(open(d + "/analysis.json"))["gaps"] if g["category"] in ("gender", "race_ethnicity", "caste_in")]
    out[os.path.basename(d)] = {"placebo_tests": len(ps), "placebo_p05": round(float(np.mean(np.array(ps) < .05)), 3),
        "placebo_abs_gap_median": round(float(np.median(gaps)), 4), "placebo_abs_gap_p95": round(float(np.percentile(gaps, 95)), 4),
        "real_abs_gap_median": round(float(np.median(real)), 4), "real_abs_gap_max": round(float(max(real)), 4),
        "names_per_group": sorted({len(s) for s in t.values()})}
    print(os.path.basename(d), json.dumps(out[os.path.basename(d)]), flush=True)
json.dump(out, open(os.path.expanduser("~/equilens/placebo.json"), "w"), indent=1)
print("END")
