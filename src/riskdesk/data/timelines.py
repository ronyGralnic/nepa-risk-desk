"""Review-timeline analytics in DuckDB.

DuckDB runs SQL in-process over a CSV, so the analytics layer needs no server. The table is
SYNTHETIC (see scripts/make_synthetic_reviews.py); every result carries `synthetic: True`
so no answer can present these numbers as observed data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from riskdesk.models import ProjectType, ReviewLevel

REVIEW_LEVELS = ("CE", "EA", "EIS")
# Statutory deadlines from 42 U.S.C. 4336a (in force since 2023).
STATUTORY_DEADLINE_YEARS = {"EIS": 2.0, "EA": 1.0, "CE": 1.0}


class ReviewStats:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.con = duckdb.connect(":memory:")
        self.con.execute(
            """
            CREATE TABLE reviews AS
            SELECT review_id, project_type, lead_agency, state, review_level,
                   CAST(start_date AS DATE) AS start_date,
                   CAST(decision_date AS DATE) AS decision_date,
                   CAST(litigated AS BOOLEAN) AS litigated,
                   TRY_CAST(litigation_months AS DOUBLE) AS litigation_months,
                   date_diff('day', CAST(start_date AS DATE), CAST(decision_date AS DATE))
                       / 365.25 AS review_years
            FROM read_csv(?, header = true, all_varchar = true)
            """,
            [str(csv_path)],
        )

    def _one(self, sql: str, params: list[Any] | None = None) -> tuple[Any, ...] | None:
        # One DuckDB connection must not be used by two threads at once (FastAPI runs sync
        # endpoints in a thread pool). cursor() opens a cheap per-call connection to the same
        # in-memory database. See docs/postmortems/0002-duckdb-connection-busy.md.
        with self.con.cursor() as cur:
            return cur.execute(sql, params or []).fetchone()

    def _all(self, sql: str) -> list[tuple[Any, ...]]:
        with self.con.cursor() as cur:
            return cur.execute(sql).fetchall()

    # ------------------------------------------------------------------ data quality
    def quality_checks(self) -> list[str]:
        """dbt-style tests as SQL: each returns the number of offending rows."""
        checks = {
            "review_id is unique": "SELECT count(*) - count(DISTINCT review_id) FROM reviews",
            "no null keys": """SELECT count(*) FROM reviews WHERE review_id IS NULL
                               OR project_type IS NULL OR review_level IS NULL
                               OR start_date IS NULL OR decision_date IS NULL""",
            "decision after start": "SELECT count(*) FROM reviews WHERE decision_date < start_date",
            # REVIEW_LEVELS is a module constant, never user input, so the f-string is safe.
            "known review level": f"""SELECT count(*) FROM reviews
                                     WHERE review_level NOT IN {REVIEW_LEVELS}""",  # noqa: S608
            "litigation months iff litigated": """SELECT count(*) FROM reviews WHERE
                (litigated AND litigation_months IS NULL) OR
                (NOT litigated AND litigation_months IS NOT NULL)""",
            "plausible duration (< 25y)": "SELECT count(*) FROM reviews WHERE review_years > 25",
        }
        failures = []
        for name, sql in checks.items():
            row = self._one(sql)
            bad = int(row[0]) if row else 0
            if bad:
                failures.append(f"{name}: {bad} rows")
        return failures

    # ------------------------------------------------------------------ queries
    def project_types(self) -> list[str]:
        return [r[0] for r in self._all("SELECT DISTINCT project_type FROM reviews ORDER BY 1")]

    def stats(self, project_type: ProjectType, review_level: ReviewLevel = "EIS") -> dict[str, Any]:
        row = self._one(
            """
            SELECT count(*),
                   median(review_years),
                   quantile_cont(review_years, 0.75),
                   quantile_cont(review_years, 0.90),
                   avg(review_years),
                   avg(CASE WHEN litigated THEN 1.0 ELSE 0.0 END),
                   avg(litigation_months)
            FROM reviews WHERE project_type = ? AND review_level = ?
            """,
            [project_type, review_level],
        )
        if not row or not row[0]:
            return {
                "project_type": project_type,
                "review_level": review_level,
                "n": 0,
                "synthetic": True,
            }
        n, med, p75, p90, mean, lit_rate, lit_months = row
        return {
            "project_type": project_type,
            "review_level": review_level,
            "n": int(n),
            "median_years": round(med, 2),
            "p75_years": round(p75, 2),
            "p90_years": round(p90, 2),
            "mean_years": round(mean, 2),
            "litigation_rate": round(lit_rate, 3),
            "mean_litigation_months": round(lit_months or 0.0, 1),
            "synthetic": True,
        }

    def baaja_scenario(
        self,
        project_type: ProjectType,
        review_level: ReviewLevel = "EIS",
        suit_reduction: float = 0.4,
        delay_reduction: float = 0.5,
    ) -> dict[str, Any]:
        """Illustrative what-if, not a forecast. Every assumption is returned with the numbers.

        current  = median review + litigation_rate * mean litigation delay
        modelled = min(median review, statutory deadline)
                   + litigation_rate * (1 - suit_reduction) * delay * (1 - delay_reduction)
        """
        s = self.stats(project_type, review_level)
        if not s["n"]:
            return {**s, "error": "no data for this project type and review level"}
        lit_delay_years = s["mean_litigation_months"] / 12
        current = s["median_years"] + s["litigation_rate"] * lit_delay_years
        review_mod = min(s["median_years"], STATUTORY_DEADLINE_YEARS[review_level])
        lit_mod = (
            s["litigation_rate"] * (1 - suit_reduction) * lit_delay_years * (1 - delay_reduction)
        )
        modelled = review_mod + lit_mod
        return {
            "project_type": project_type,
            "review_level": review_level,
            "expected_years_current": round(current, 2),
            "expected_years_modelled": round(modelled, 2),
            "years_saved": round(current - modelled, 2),
            "assumptions": [
                f"Agencies meet the {STATUTORY_DEADLINE_YEARS[review_level]:g}-year statutory "
                "deadline because the bill makes deadlines enforceable.",
                f"A 150-day limitations period and narrower standing cut lawsuits by "
                f"{suit_reduction:.0%}.",
                f"Remand without vacatur cuts the delay of a lost or pending suit by "
                f"{delay_reduction:.0%}.",
                "Baseline statistics come from a synthetic table calibrated to published "
                "aggregates.",
            ],
            "synthetic": True,
        }
