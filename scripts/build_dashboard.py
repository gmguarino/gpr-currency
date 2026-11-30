"""Build a self-contained HTML dashboard from the monthly USA-mentions CSV (and the GPR sums, if present).

Embeds the CSV data into scripts/dashboard_template.html (no external libraries or
network access needed) and writes docs/usa_mentions_dashboard.html.

Usage: uv run python scripts/build_dashboard.py
"""

import argparse
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


GPR_COLS = ["gpr_candidates", "gpr_sum", "gpr_high", "sanction_sum", "sanction_high"]


def add_gpr(df: pd.DataFrame, path: Path, key: str) -> pd.DataFrame:
    """Merge the per-period GPR sums (periods without a candidate article count 0)."""
    if not path.exists():
        print(f"No GPR file at {path}: GPR metrics are skipped")
        return df
    df = df.merge(pd.read_csv(path), on=key, how="left")
    df[GPR_COLS] = df[GPR_COLS].fillna(0).astype(int)
    print(f"Added GPR from {path}: {int(df['gpr_candidates'].sum())} scored candidates")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv", type=Path, default=Path("data/processed/usa_mentions_monthly.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("docs/usa_mentions_dashboard.html")
    )
    parser.add_argument(
        "--gpr-monthly", type=Path, default=Path("data/processed/gpr_monthly.csv"),
        help="monthly GPR sums from gpr_aggregates.py; skipped if missing",
    )
    parser.add_argument(
        "--gpr-weekly", type=Path, default=Path("data/processed/gpr_weekly.csv"),
        help="weekly GPR sums from gpr_aggregates.py; skipped if missing",
    )
    parser.add_argument(
        "--weekly", type=Path, default=Path("data/processed/usa_mentions_weekly.csv"),
        help="weekly CSV from weekly_aggregates.py; enables the Monthly/Weekly toggle; skipped if missing",
    )
    parser.add_argument(
        "--gpr-daily", type=Path, default=Path("data/processed/gpr_daily.csv"),
        help="daily GPR sums from gpr_aggregates.py; skipped if missing",
    )
    parser.add_argument(
        "--daily", type=Path, default=Path("data/processed/usa_mentions_daily.csv"),
        help="daily CSV from weekly_aggregates.py; enables the Daily view; skipped if missing",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv).sort_values("month")
    df = add_gpr(df, args.gpr_monthly, "month")
    weekly = "null"
    if args.weekly.exists():
        wk = add_gpr(pd.read_csv(args.weekly).sort_values("week_start"), args.gpr_weekly, "week_start")
        weekly = json.dumps(wk.to_dict(orient="list"), ensure_ascii=False)
        print(f"Added {len(wk)} weeks (Monthly/Weekly toggle enabled)")
    daily = "null"
    if args.daily.exists():
        dy = pd.read_csv(args.daily).sort_values("date")
        dy = add_gpr(dy[dy["articles_total"] > 0], args.gpr_daily, "date")  # a day without an article has no shares
        daily = json.dumps(dy.round(4).to_dict(orient="list"), ensure_ascii=False)
        print(f"Added {len(dy)} days (Daily view enabled)")
    data = json.dumps(df.to_dict(orient="list"), ensure_ascii=False)
    html = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__DATA__", data)
        .replace("__WEEKLY__", weekly)
        .replace("__DAILY__", daily)
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(df)} months)")


if __name__ == "__main__":
    main()
