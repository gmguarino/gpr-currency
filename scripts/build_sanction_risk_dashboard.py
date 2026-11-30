"""Build the self-contained R^US dashboard (perceived risk of US/allied sanctions on China).

Embeds sanction_risk_monthly.csv (and the weekly CSV if present) from sanction_risk_aggregates.py into
scripts/sanction_risk_dashboard_template.html (hand-written SVG, no external libraries) and writes
docs/sanction_risk_dashboard.html. The page recomputes F, I, P, R from the additive sums, so kappa and the
third-country weight lambda can be changed in the browser without rescoring.

Usage: uv run python scripts/build_sanction_risk_dashboard.py [--lambda-third 0.5]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("sanction_risk_dashboard_template.html")
PROC = Path("data/processed")
SUM_COLS = [f"{n}_{part}" for n in ("sum_tau", "sum_tau_v", "sum_tau_fin", "sum_tau_v_fin") for part in ("direct", "lesson")]
COLS = ["articles_total", "n_relevant", *(f"n_threat{k}" for k in range(4)), *SUM_COLS]


def load(path: Path, key: str) -> dict:
    df = pd.read_csv(path).sort_values(key)
    missing = [c for c in [key, *COLS] if c not in df]
    if missing:
        raise SystemExit(f"{path} lacks {missing}: rerun scripts/sanction_risk_aggregates.py.")
    return df[[key, *COLS]].to_dict(orient="list")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--monthly", type=Path, default=PROC / "sanction_risk_monthly.csv")
    p.add_argument("--weekly", type=Path, default=PROC / "sanction_risk_weekly.csv", help="enables the Monthly/Weekly toggle; skipped if missing")
    p.add_argument("--scores", type=Path, default=PROC / "sanction_risk_scores.csv", help="only to report how many articles were scored")
    p.add_argument("--lambda-third", type=float, default=0.5, help="initial weight of third-country-lesson articles")
    p.add_argument("--out", type=Path, default=Path("docs/sanction_risk_dashboard.html"))
    a = p.parse_args()
    if not a.monthly.exists():
        raise SystemExit(f"{a.monthly} not found: run scripts/sanction_risk_aggregates.py first.")
    monthly = load(a.monthly, "month")
    weekly = load(a.weekly, "week_start") if a.weekly.exists() else None
    scored = len(pd.read_csv(a.scores, usecols=["article_id"])) if a.scores.exists() else 0
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__DATA__", json.dumps(monthly)).replace("__WEEKLY__", json.dumps(weekly))
            .replace("__META__", json.dumps({"scored": scored, "lambda": a.lambda_third})))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"Wrote {a.out} ({len(monthly['month'])} months{', weekly view enabled' if weekly else ''}; {scored} scored articles)")


if __name__ == "__main__":
    main()
