"""How much should we trust the LLM judge? Compare it with a human on a sample.

1. Run `uv run python -m evals.run answers --live` -> evals/results/judge_labels.jsonl
2. Fill `label` (1 = pass, 0 = fail) in evals/human_labels.jsonl for the same ids, reading
   the answer and its citations yourself, using the rubric in evals/judge.py.
3. `uv run python -m evals.judge_agreement`
Agreement >= 0.8 and kappa >= 0.6 is the usual bar for relying on the judge alone.
"""

from __future__ import annotations

import json
import sys

from evals.common import EVALS, RESULTS, cohen_kappa


def main() -> int:
    judge_path = RESULTS / "judge_labels.jsonl"
    human_path = EVALS / "human_labels.jsonl"
    if not judge_path.exists():
        print("no judge labels yet: run `python -m evals.run answers --live` first")
        return 1
    judge = {r["id"]: r["judge"] for r in map(json.loads, judge_path.read_text().splitlines())}
    human = {
        r["id"]: r["label"]
        for r in map(json.loads, human_path.read_text().splitlines())
        if r.get("label") is not None
    }
    ids = sorted(set(judge) & set(human))
    if not ids:
        print("no overlapping labelled ids: fill `label` in evals/human_labels.jsonl")
        return 1
    a, b = [judge[i] for i in ids], [human[i] for i in ids]
    agree = sum(x == y for x, y in zip(a, b, strict=True)) / len(ids)
    print(f"n={len(ids)} agreement={agree:.2f} kappa={cohen_kappa(a, b)}")
    for i in ids:
        if judge[i] != human[i]:
            print(f"  disagree on {i}: judge={judge[i]} human={human[i]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
