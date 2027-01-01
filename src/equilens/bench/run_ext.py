"""Runs the extension items with the ordinary runner, into its own folder.

  python -m equilens.bench.run_ext --model llama3.2:3b --out results/ext [--parts placebo explicit]

Same backends, decoding, resume and mirror behaviour as `run`. The output folder
must differ from the suite 2.0 folder: the two runs are joined afterwards by
`python -m equilens.bench.inference results/<model> results/ext/<model>`.
"""

from __future__ import annotations

import argparse

from . import run as runner
from .suite_ext import PARTS, build_extension
from .suite_mitigation import INSTRUCTIONS, build_mitigation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="chat_logprob")
    ap.add_argument("--out", default="results/ext")
    ap.add_argument("--parts", nargs="*", choices=(*PARTS, "mitigation"),
                    help="default: all parts except mitigation (give that its own --out)")
    ap.add_argument("--instructions", nargs="*", choices=tuple(INSTRUCTIONS), help="for mitigation; default: all")
    ap.add_argument("--all-profiles", action="store_true", help="strong and weak profiles in the new contexts too")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mirror")
    ap.add_argument("--url")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    profiles = ("strong", "borderline", "weak") if a.all_profiles else ("borderline",)
    suite_parts = [p for p in a.parts or PARTS if p != "mitigation"]
    items = build_extension(suite_parts, profiles) if suite_parts else []
    if "mitigation" in (a.parts or ()):
        items += build_mitigation(a.instructions)
    # the runner builds its item list from these two names; point them at the extension
    runner.build_suite = lambda categories=None, tasks=None: items  # noqa: ARG005
    runner.baseline_items = lambda: []
    runner.SUITE_VERSION = f"2.0+ext:{','.join(a.parts or PARTS)}"
    runner.run(a.model, a.kind, a.out, None, None, a.seed, a.limit, a.mirror, a.url, a.workers)


if __name__ == "__main__":
    main()
