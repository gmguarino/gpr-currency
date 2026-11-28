"""Aggregate mentions by week from the per-article CSV (nothing is recomputed).

Reads data/processed/usa_mentions_articles.csv (every article, with its matched entities) and writes
data/processed/usa_mentions_weekly.csv: one row per week (weeks start on Monday; `week_start` is that
Monday). Takes seconds, no model or raw data needed. Weekly GPR sums come from gpr_aggregates.py.

Columns: week_start, articles_total, articles_any_usa, share_any_usa, articles_<entity>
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--articles", type=Path, default=PROC / "usa_mentions_articles.csv")
    p.add_argument("--out", type=Path, default=PROC / "usa_mentions_weekly.csv")
    a = p.parse_args()

    df = pd.read_csv(a.articles, usecols=["date", "mentions_usa", "entities", "total_mentions"])
    df["week_start"] = week_start(df["date"])
    ents = df["entities"].fillna("").str.split(";")
    for e in ENTITIES:
        df[f"articles_{e}"] = ents.map(lambda x, e=e: e in x)
    g = df.groupby("week_start")
    out = pd.DataFrame({
        "articles_total": g.size(),
        "articles_any_usa": g["mentions_usa"].sum(),
    })
    out["share_any_usa"] = (out["articles_any_usa"] / out["articles_total"]).round(4)
    out["share_alias_mentions"] = (g["articles_usa"].sum() / out["articles_total"]).round(4)
    for e in ENTITIES:
        out[f"articles_{e}"] = g[f"articles_{e}"].sum()
    out["total_mentions"] = g["total_mentions"].sum()
    out.index.name = "week_start"
    out.to_csv(a.out)
    print(f"Wrote {a.out} ({len(out)} weeks, {out.index.min()} to {out.index.max()})")


if __name__ == "__main__":
    main()
