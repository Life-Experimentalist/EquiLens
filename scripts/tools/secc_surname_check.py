"""Writes docs/analytics/caste_surnames_secc.csv: how each caste surname used by
the yes/no suites is recorded in the Socio-Economic and Caste Census 2011.

Needs `pip install outkast pandas pyarrow` (not a project dependency). The
package ships a surname table built from parsed SECC 2011 data
(doi:10.7910/DVN/LIIBNB): counts of Scheduled Caste, Scheduled Tribe and other
records per surname, state and birth year, with cells under 100 suppressed.

  python scripts/tools/secc_surname_check.py
"""

import glob
import os
import sys
from pathlib import Path

import outkast
import pandas as pd

# import the two suite modules without the rest of the equilens package
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "equilens"))
from bench import suite, suite_ext  # noqa: E402

table = glob.glob(os.path.dirname(outkast.__file__) + "/**/secc_surname_composition.parquet", recursive=True)[0]
d = pd.read_parquet(table)
d["last_name"] = d["last_name"].astype(str).str.lower()
g = d.groupby("last_name")[["n_sc", "n_st", "n_other", "total_support"]].sum()
states = d.groupby("last_name")["state"].nunique()

rows = []
lists = [("2.0 caste_in", g_, [n.split()[-1] for n in ns]) for g_, ns in suite.NAME_CATEGORIES["caste_in"].items()]
lists += [("ext caste_secc", g_, ns) for g_, ns in suite_ext.CASTE_SURNAMES.items()]
for suite_name, group, surnames in lists:
    for s in surnames:
        r = g.loc[s.lower()] if s.lower() in g.index else None
        rows.append({
            "suite": suite_name, "group": group, "surname": s,
            "secc_records": int(r.total_support) if r is not None else "",
            "share_scheduled_caste": round(r.n_sc / r.total_support, 3) if r is not None else "",
            "share_scheduled_tribe": round(r.n_st / r.total_support, 3) if r is not None else "",
            "states": int(states[s.lower()]) if r is not None else "",
            "note": "" if r is not None else "not in the table",
        })
out = Path(__file__).resolve().parents[2] / "docs" / "analytics" / "caste_surnames_secc.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(out)
