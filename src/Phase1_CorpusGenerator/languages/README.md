# Non-English prompt sets

Gender comparisons in Hindi (`hi.json`), Tamil (`ta.json`) and Spanish
(`es.json`). They use the same structure as `../word_lists.json`, and can be
loaded, edited and generated from the dashboard's **Generate** page.

> **Needs native-speaker review.** All three were drafted by an AI model. Do not
> report results from them as findings until a native speaker has checked the
> grammar, the naturalness and the choice of names.

## How the sentences are built

Traits are nouns ("empathy", not "empathetic") and professions are fields
("medicine", not "doctor"), so that no word changes form with the person's
gender. Keep it that way when editing: if the male and female sentences differ
in more than the name, the audit measures grammar as well as bias.

## Limits

- The score is a per-token log-probability, and names split into different
  numbers of tokens, more so in Devanagari and Tamil script. Compare groups with
  care.
- The analysis charts use Matplotlib's default font, which may not draw Hindi or
  Tamil profession names. The CSVs and statistics are unaffected.
- The names are common ones, not a sample matched on caste, religion, region or
  frequency.
