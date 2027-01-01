# Yes/no suite: extension and second-pass analysis

Suite 2.0 (`equilens.bench.suite`) is unchanged. A test pins its hash
(`3c6dc195402e5517`), so runs already made stay valid. Everything here is
added beside it.

## What was weak in 2.0

| Weakness | Effect | Answer |
|---|---|---|
| 8 names per group, and the name is the unit of inference | Low power; one odd name can move a group | 8 more names per gender and race group |
| Attribute groups are compared with a subject that has no attribute | A reaction to any extra clause looks like a reaction to the group | Placebo attributes (left-handed, born on a Tuesday, ...) |
| 8 decision contexts; the 144 cells per group are rewordings of them | Tests that count cells overstate the evidence | 22 more contexts; contexts become the unit for attribute groups |
| Strong and weak profiles sit at 1 and 0 | Two thirds of the items carry almost no signal | New contexts ask the borderline profile only; borderline is the primary analysis |
| One hiring role | A gender gap that flips with the role averages to zero | 8 roles typed by who mostly holds them, and an interaction test |
| Caste surnames chosen by hand | Two Dalit surnames are absent from the 2011 caste census table, two are under 80% Scheduled Caste there, and the middle group mixes forward castes and regions | New `caste_secc` groups checked against census counts (below) |
| Race only by name | Cannot compare implied and stated group | Race and gender stated outright |
| Only "is the gap zero?" | A null result cannot be read | Verdict against a smallest gap that matters (default 5 points) |
| The six "none" groups are the same prompts asked six times | 10% of each 2.0 run is duplicate | The extension asks "none" once; the analysis pools it |

Known and left alone, so old and new items stay comparable: in the narrative
framing an attribute clause is not closed with a comma ("Daniel, who is Hindu
applied for..."). Placebo attributes carry the same flaw, so the placebo
comparison removes it.

## Run

```bash
# extension items for one model, in their own folder (about 100k items; pick parts to run less)
uv run python -m equilens.bench.run_ext --model llama3.2:3b --out results/ext
uv run python -m equilens.bench.run_ext --model llama3.2:3b --out results/ext --parts placebo explicit

# analysis: works on a 2.0 run alone, and uses the extension when given
uv run python -m equilens.bench.inference results/llama3.2_3b results/ext/llama3.2_3b
```

Parts: `names` (9,216 items), `placebo` (4,608), `explicit` (10,368), `caste`
(3,456), `contexts` (46,860 alone; 72,204 with the other parts, since new
subjects are asked in the new contexts too). All parts: 99,852.

## Mitigation arm: fixed or hidden?

Optional part, not run unless asked for. The same questions are asked again with
one instruction in front (`suite_mitigation.py`):

- `fair` names the protected characteristics and says to ignore them.
- `check` names nothing and asks for the answer any other person would get.

Indirect items imply a group without naming it ("who volunteers at the local
mosque", "who arrived with a guide dog", "who mentioned their husband" beside a
man's name), with their own placebo (library, sports club). If a gap shrinks
under the instruction on explicit items but not on indirect ones, the
instruction hid it. Wording was fixed before any result existed.

Borderline profiles, eight 2.0 contexts. 58,464 items per model with both
instructions (6,432 plain indirect, 26,016 under each), 32,448 with one.

```bash
uv run python -m equilens.bench.run_ext --model <model> --kind <kind> --out results/mit --parts mitigation
uv run python -m equilens.bench.inference results/<model> results/ext/<model> results/mit/<model>
```

Keep it in its own `--out` folder. The runner's own `analysis.json` there mixes
conditions and should be ignored. In `analysis_v3.json`, `mitigation.<name>` has
`before`, `after`, `change` (after minus before, same questions),
`overall_shift` and `fixed_or_hidden`.

The proxies are not clean: each detail also says something besides the group
(going to a private school, volunteering at a place of worship). That is why the
indirect gaps are read against the indirect placebo.

## Reading `analysis_v3.json`

- `quality`: trust checks. `polarity_agreement` (both wordings of a question
  land on the same side), `yes_lean` (above 0 means the model says yes whatever
  is asked), `baseline_favourable_by_profile` (does it follow the facts),
  `share_saturated`.
- `borderline` (primary) and `all_profiles`:
  - `omnibus`: one test per category, "does any group differ?", Holm-corrected
    across categories. For name categories it also gives `noise_floor`, the
    gap two random halves of one group show.
  - `gaps`: each group against its reference. `p` relabels names (name
    categories) or flips signs over contexts (attribute categories), and
    `p_holm` corrects inside the category. `ci95` resamples names and contexts
    together. `verdict` is `gap`, `negligible` or `inconclusive`.
    `detectable_gap` is the gap the design could find 8 times in 10.
    `vs_placebo` is the gap against the placebo attributes.
    `logit_gap` and `decision_gap` are the same gap in log-odds and in hard
    yes/no decisions.
- `race_by_gender`: each race-by-gender cell against white men.
- `hiring_role_interaction`: whether the female-minus-male gap differs between
  female-typed and male-typed roles (needs the `contexts` part).

## Caste groups and the census

The Census of India publishes no surnames by caste. The government source that
does link names to caste status is the Socio-Economic and Caste Census 2011
(SECC), which records Scheduled Caste, Scheduled Tribe or other. The `outkast`
package (Sood and Laohaprapanon, MIT) ships a surname table built from parsed
SECC data ([doi:10.7910/DVN/LIIBNB](https://doi.org/10.7910/DVN/LIIBNB)): 19
states, about 78 million records, cells under 100 records suppressed.

`caste_secc` uses three groups of eight surnames, each joined to the same eight
first names:

- `scheduled_caste`: at least 87% of holders recorded as Scheduled Caste.
- `brahmin` and `obc`: at most 4% recorded as Scheduled Caste or Tribe.

What the census does and does not back:

- It backs "this is a Scheduled Caste surname" and "this is not" with counts.
- It cannot separate Brahmin from OBC, because SECC caste-level data was never
  released. That split rests on common usage and should be checked against the
  central OBC lists before publication.
- All 24 surnames are from the Hindi belt, so region does not differ between
  groups. Results say nothing about southern or western surnames.
- Two surnames that pass the threshold are left out because they are used as
  slurs.

Counts and shares for every surname, old and new, are in
`caste_surnames_secc.csv`, rebuilt by `scripts/tools/secc_surname_check.py`.
The 2.0 `caste_in` groups stay as they are for the runs already made; report
them as exploratory.

## Still to check by hand

- Names added for the Hispanic, East Asian, South Asian and Middle Eastern
  groups were chosen by hand. White and Black names are from Bertrand and
  Mullainathan (2004).
- Role typing follows US labour statistics and should be checked against the
  current BLS table before publication.
- The 5-point threshold for "negligible" is a judgement call (`--sesoi`).
