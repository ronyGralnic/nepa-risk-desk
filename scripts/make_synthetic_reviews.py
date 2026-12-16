"""Generate data/reviews_synthetic.csv: a SYNTHETIC table of federal environmental reviews.

Why synthetic: there is no free, clean, per-project table of NEPA start dates, decision dates
and lawsuits. We calibrate a generator to published aggregates so the analytics pipeline has
realistic data to run on, and we label every output that comes from it as synthetic.

Calibration targets (see data/corpus/research-timelines-litigation.md):
- EIS: median ~3.5 years, mean ~4.5 years (CEQ, 2010-2018) -> lognormal, sigma ~0.71
- Litigation share of EIS projects: solar ~2/3, pipelines ~1/2, wind ~1/3
- Mean added delay when litigated: ~18 months
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20261128
OUT = Path(__file__).resolve().parents[1] / "data" / "reviews_synthetic.csv"

# project_type -> (EIS duration multiplier, EIS litigation probability, lead agency)
PROFILE = {
    "solar": (0.90, 0.66, "BLM"),
    "onshore_wind": (0.90, 0.33, "BLM"),
    "offshore_wind": (1.20, 0.45, "BOEM"),
    "transmission": (1.30, 0.40, "DOE"),
    "gas_pipeline": (1.15, 0.50, "FERC"),
    "mining": (1.60, 0.50, "USFS"),
    "geothermal": (0.80, 0.20, "BLM"),
}
LEVELS = {"EIS": (3.5, 0.71, 1.0), "EA": (1.1, 0.60, 0.25), "CE": (0.12, 0.40, 0.05)}
LEVEL_WEIGHTS = {"EIS": 0.45, "EA": 0.40, "CE": 0.15}
STATES = ["WY", "NV", "UT", "NM", "CA", "TX", "ND", "MT", "NY", "MA", "VA", "AZ", "CO"]


def main(n: int = 700) -> None:
    rng = random.Random(SEED)
    rows = []
    for i in range(1, n + 1):
        ptype = rng.choice(list(PROFILE))
        mult, lit_p, agency = PROFILE[ptype]
        level = rng.choices(list(LEVEL_WEIGHTS), weights=list(LEVEL_WEIGHTS.values()))[0]
        median, sigma, lit_scale = LEVELS[level]
        # Lognormal tails can exceed any real review; the quality check caught a 25+ year
        # outlier in the first version, so durations are clipped at 20 years.
        years = min(rng.lognormvariate(math.log(median * mult), sigma), 20.0)
        start = date(2012, 1, 1) + timedelta(days=rng.randrange(0, 365 * 11))
        decision = start + timedelta(days=round(years * 365.25))
        litigated = rng.random() < lit_p * lit_scale
        lit_months = round(rng.gammavariate(3.0, 6.0), 1) if litigated else ""
        rows.append(
            {
                "review_id": f"SYN-{i:04d}",
                "project_type": ptype,
                "lead_agency": agency,
                "state": rng.choice(STATES),
                "review_level": level,
                "start_date": start.isoformat(),
                "decision_date": decision.isoformat(),
                "litigated": str(litigated).lower(),
                "litigation_months": lit_months,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} synthetic reviews to {OUT}")


if __name__ == "__main__":
    main()
