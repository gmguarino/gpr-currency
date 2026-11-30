"""Aggregate mentions by week and by day from the per-article CSV (nothing is recomputed).

Reads data/processed/usa_mentions_articles.csv (every article, with its matched entities) and writes
  data/processed/usa_mentions_weekly.csv: one row per week (weeks start on Monday; `week_start` is that Monday)
  data/processed/usa_mentions_daily.csv:  one row per calendar day (`date`, YYYY-MM-DD; days without an article are
                                          kept with zero counts so the series has no gaps)
Takes seconds, no model or raw data needed. GPR and R^US sums come from gpr_aggregates.py and
sanction_risk_aggregates.py.

Columns: week_start | date, articles_total, articles_any_usa, share_any_usa, articles_<entity>
(per entity, article counts), share_alias_mentions (USA-alias articles / total), total_mentions
(all entities; raw per-entity mentions exist only in the monthly file).

Usage: uv run python scripts/weekly_aggregates.py
"""

import argparse
from pathlib import Path

import pandas as pd

from usa_mentions import ENTITIES

PROC = Path("data/processed")


def week_start(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")


def aggregate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-period counts. ``df`` has the article columns plus ``key`` and one ``articles_<entity>`` flag per entity."""
    g = df.groupby(key)
    out = pd.DataFrame({
        "articles_total": g.size(),
        "articles_any_usa": g["mentions_usa"].sum(),
    })
    out["share_any_usa"] = (out["articles_any_usa"] / out["articles_total"]).round(4)
    out["share_alias_mentions"] = (g["articles_usa"].sum() / out["articles_total"]).round(4)
    for e in ENTITIES:
        out[f"articles_{e}"] = g[f"articles_{e}"].sum()
    out["total_mentions"] = g["total_mentions"].sum()
    out.index.name = key
    return out


def fill_days(daily: pd.DataFrame) -> pd.DataFrame:
    """Add the calendar days without any article (zero counts) so the daily series is gapless."""
    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D").strftime("%Y-%m-%d")
    out = daily.reindex(days)
    shares = ["share_any_usa", "share_alias_mentions"]
    out[shares] = out[shares].fillna(0)
    out = out.fillna(0).astype({c: int for c in out.columns if c not in shares})
    out.index.name = daily.index.name
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--articles", type=Path, default=PROC / "usa_mentions_articles.csv")
    p.add_argument("--out", type=Path, default=PROC / "usa_mentions_weekly.csv")
    p.add_argument("--daily-out", type=Path, default=PROC / "usa_mentions_daily.csv")
    a = p.parse_args()

    df = pd.read_csv(a.articles, usecols=["date", "mentions_usa", "entities", "total_mentions"])
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")  # also accepts YYYY.MM.DD
    df["week_start"] = week_start(df["date"])
    ents = df["entities"].fillna("").str.split(";")
    for e in ENTITIES:
        df[f"articles_{e}"] = ents.map(lambda x, e=e: e in x)
    weekly = aggregate(df, "week_start")
    weekly.to_csv(a.out)
    print(f"Wrote {a.out} ({len(weekly)} weeks, {weekly.index.min()} to {weekly.index.max()})")
    daily = fill_days(aggregate(df, "date"))
    daily.to_csv(a.daily_out)
    print(f"Wrote {a.daily_out} ({len(daily)} days, {daily.index.min()} to {daily.index.max()}; "
          f"{int((daily['articles_total'] == 0).sum())} without an article)")


if __name__ == "__main__":
    main()
