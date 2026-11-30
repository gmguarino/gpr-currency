"""Aggregate the per-article GPR scores by month, by week and by day (nothing is rescored, no model needed).

Reads data/processed/gpr_scores.csv (the stage-2 scores of the candidate articles; every other article scores 0)
and writes gpr_monthly.csv, gpr_weekly.csv and gpr_daily.csv with, per period:
  gpr_candidates  candidate articles scored by the model
  gpr_sum         sum of their 0-4 scores (the numerator of both indices)
  gpr_high        articles scored 3 or 4 (high / severe risk)
  sanction_sum    sum of their 0-4 sanction-risk scores
  sanction_high   articles with a sanction score of 3 or 4 (measures imposed or sweeping)
The dashboard (build_dashboard.py) divides these by the article counts of usa_mentions_monthly.csv / _weekly.csv / _daily.csv:
  GPR (all articles)   = gpr_sum / articles_total            (x100: risk points per 100 articles, as in AI-GPR)
  GPR (USA articles)   = gpr_sum / articles_any_usa          (x100: per 100 USA-mentioning articles)
  share high risk      = gpr_high / articles_total
  Sanction risk (all / USA articles) and share high sanction risk: the same with sanction_sum / sanction_high
Dividing there keeps rolling averages exact (sum over the window / sum over the window). Weeks start on Monday. Days without a scored candidate are simply absent (the dashboard counts them as 0).

Usage: uv run python scripts/gpr_aggregates.py
"""

import argparse
from pathlib import Path

import pandas as pd

from weekly_aggregates import week_start

PROC = Path("data/processed")


def aggregate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    g, h = df.groupby(key)["gpr_score"], df.groupby(key)["sanction_score"]
    out = pd.DataFrame({
        "gpr_candidates": g.size(), "gpr_sum": g.sum(), "gpr_high": g.apply(lambda s: int((s >= 3).sum())),
        "sanction_sum": h.sum(), "sanction_high": h.apply(lambda s: int((s >= 3).sum())),
    })
    out.index.name = key
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", type=Path, default=PROC / "gpr_scores.csv")
    p.add_argument("--monthly-out", type=Path, default=PROC / "gpr_monthly.csv")
    p.add_argument("--weekly-out", type=Path, default=PROC / "gpr_weekly.csv")
    p.add_argument("--daily-out", type=Path, default=PROC / "gpr_daily.csv")
    a = p.parse_args()
    if not a.scores.exists():
        raise SystemExit(f"{a.scores} not found: run scripts/score_gpr.py first.")
    df = pd.read_csv(a.scores).dropna(subset=["gpr_score", "sanction_score"])
    df["month"] = df["date"].str[:7]
    df["week_start"] = week_start(df["date"])
    monthly, weekly, daily = aggregate(df, "month"), aggregate(df, "week_start"), aggregate(df, "date")
    monthly.to_csv(a.monthly_out)
    weekly.to_csv(a.weekly_out)
    daily.to_csv(a.daily_out)
    print(f"{len(df)} scored candidates, mean GPR {df['gpr_score'].mean():.2f}, mean sanction {df['sanction_score'].mean():.2f}. "
          f"Wrote {a.monthly_out} ({len(monthly)} months), {a.weekly_out} ({len(weekly)} weeks) and {a.daily_out} ({len(daily)} days)")


if __name__ == "__main__":
    main()
