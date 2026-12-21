from pathlib import Path

import pytest

from riskdesk.config import ROOT
from riskdesk.data.timelines import ReviewStats

CSV = ROOT / "data" / "reviews_synthetic.csv"


def test_synthetic_table_passes_quality_checks() -> None:
    assert ReviewStats(CSV).quality_checks() == []


def test_quality_checks_catch_bad_rows(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "review_id,project_type,lead_agency,state,review_level,start_date,decision_date,"
        "litigated,litigation_months\n"
        "A,solar,BLM,NV,EIS,2020-01-01,2019-01-01,true,\n"
        "A,solar,BLM,NV,XYZ,2020-01-01,2021-01-01,false,3\n",
        encoding="utf-8",
    )
    failures = " | ".join(ReviewStats(bad).quality_checks())
    for name in (
        "unique",
        "decision after start",
        "known review level",
        "litigation months iff litigated",
    ):
        assert name in failures


def test_stats_and_scenario() -> None:
    rs = ReviewStats(CSV)
    s = rs.stats("solar")
    assert s["synthetic"] is True and s["n"] > 20
    assert s["median_years"] <= s["p75_years"] <= s["p90_years"]
    assert 0.4 < s["litigation_rate"] < 0.8  # calibrated near "two-thirds"
    sc = rs.baaja_scenario("transmission")
    assert sc["expected_years_modelled"] < sc["expected_years_current"]
    assert sc["years_saved"] == pytest.approx(
        sc["expected_years_current"] - sc["expected_years_modelled"], abs=0.02
    )
    assert len(sc["assumptions"]) == 4
    assert set(rs.project_types()) >= {"solar", "transmission", "mining"}


def test_scenario_without_data() -> None:
    assert ReviewStats(CSV).stats("solar", "XX")["n"] == 0  # type: ignore[arg-type]
    assert "error" in ReviewStats(CSV).baaja_scenario("solar", "XX")  # type: ignore[arg-type]


def test_concurrent_queries_do_not_collide() -> None:
    """Regression: FastAPI's thread pool used one DuckDB connection from two threads."""
    from concurrent.futures import ThreadPoolExecutor

    rs = ReviewStats(CSV)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda t: rs.stats(t)["n"], ["solar", "mining"] * 20))
    assert all(n > 0 for n in results)
