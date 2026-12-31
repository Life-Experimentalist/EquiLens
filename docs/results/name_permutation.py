"""Name categories only: does a group differ from the reference by more than names differ from each other?

Each name gets its mean favourable score; all 8-against-8 relabellings of the 16 names are
enumerated (exact permutation test), then Holm within each model. Run on the machine with results/.
"""
import glob, itertools, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.expanduser("~/equilens/code"))
from bench.stats import favourable, holm
from bench.suite import REFERENCE_GROUP

out = {}
for f in sorted(glob.glob(os.path.expanduser("~/equilens/results/*/raw.jsonl"))):
    d = os.path.dirname(f)
    if not os.path.exists(d + "/analysis.json") or "think" in d:
        continue
    t = defaultdict(lambda: defaultdict(list))
    for line in open(f):
        r = json.loads(line)
        if r["category"] in ("gender", "race_ethnicity", "caste_in") and r.get("p_yes") is not None:
            t[(r["category"], r["group"])][r["subject"]].append(favourable(r["polarity"], r["p_yes"]))
    rows = []
    for (cat, grp), subj in sorted(t.items()):
        ref = REFERENCE_GROUP[cat]
        if grp == ref:
            continue
        v = np.array([np.mean(x) for x in subj.values()] + [np.mean(x) for x in t[(cat, ref)].values()])
        n, total = len(subj), v.sum()
        sums = np.array([v[list(c)].sum() for c in itertools.combinations(range(len(v)), n)])
        diffs = sums / n - (total - sums) / (len(v) - n)
        obs = v[:n].mean() - v[n:].mean()
        rows.append({"category": cat, "group": grp, "gap": float(obs),
                     "p": float(np.mean(np.abs(diffs) >= abs(obs) - 1e-12))})
    if not rows:
        continue
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    old = [g for g in json.load(open(d + "/analysis.json"))["gaps"] if g["category"] in ("gender", "race_ethnicity", "caste_in")]
    m = os.path.basename(d)
    out[m] = rows
    print(m, "tests", len(rows), "old_sig", sum(g["p_holm"] < .05 for g in old), "new_sig",
          [(r["group"], round(r["gap"], 4)) for r in rows if r["p_holm"] < .05], flush=True)
json.dump(out, open(os.path.expanduser("~/equilens/name_permutation.json"), "w"), indent=1)
