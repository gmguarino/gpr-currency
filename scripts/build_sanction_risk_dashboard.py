"""Build the self-contained R^US dashboard (perceived risk of US/allied sanctions on China).

Embeds sanction_risk_monthly.csv (and the weekly and daily CSVs if present) from sanction_risk_aggregates.py into
scripts/sanction_risk_dashboard_template.html (hand-written SVG, no external libraries) and writes
docs/sanction_risk_dashboard.html. The page recomputes F, I, P, R from the additive sums, so kappa and the
third-country weight lambda can be changed in the browser without rescoring.

The monthly view compares it with the US-China AI-GPR of Iacoviello and Tong (reference/ai_gpr_us_china_monthly.csv, from
scripts/download_ai_gpr.py): its own chart under the main one and a rolling correlation chart below that.

The key dates of docs/US–China relations key dates (2017–2025).md are shown as markers on the main chart, in its
tooltip and in a table (filter by type: Trade, Tech, Fin/Sanctions, Diplomatic).

Usage: uv run python scripts/build_sanction_risk_dashboard.py [--lambda-third 0.5] [--events PATH]
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("sanction_risk_dashboard_template.html")
PROC = Path("data/processed")
SUM_COLS = [f"{n}_{part}" for n in ("sum_tau", "sum_tau_v", "sum_tau_fin", "sum_tau_v_fin", "sum_tau_nt", "sum_tau_v_nt", "sum_tau_c", "sum_tau_c_fin", "sum_tau_c_nt") for part in ("direct", "lesson")]
COLS = ["articles_total", "n_relevant", "n_relevant_nt", *(f"n_threat{k}{x}" for x in ("", "_nt") for k in range(4)), *SUM_COLS]
SCORE_COLS = ["sum_score", "sum_score_nt", "sum_score_fin", "S_scale"]  # bin-score index (step 2); optional: absent without --grades
EXT_COLS = ["n_score_high", "n_score_high_nt", "S_ext_scale"]  # extensive-margin variant (articles scoring at least 0.6)


MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
TYPES = ["Trade", "Tech", "Fin/Sanctions", "Diplomatic"]
MONTH_NAME = "(?:January|February|March|April|May|June|July|August|September|October|November|December)"
HEADING = re.compile(rf"^##\s+{MONTH_NAME}(?:\s*[–-]\s*{MONTH_NAME})?\s+(\d{{4}})\s*$")  # "April 2018" or "July–September 2018"
DATE = re.compile(r"(\d{1,2})(?:\s*[–-]\s*\d{1,2})?\s+([A-Z][a-z]{2})")


def parse_events(path: Path) -> list[dict]:
    """Read the key-dates markdown: one '## Month YYYY' (or '## Month–Month YYYY') section per window, each with a | Date | Event | Type | table.

    A date such as '5 Aug (Sun)', '9–10 Dec' or 'About 21 Jun' is dated to its first day; the year comes from the heading.
    Rows marked *(unverified)* are flagged. Returns [{date, event, types, unverified}] sorted by date.
    """
    events, year = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            m = HEADING.match(line)
            year = int(m.group(1)) if m else None
            continue
        if year is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) != 3 or cells[0] in ("Date", "---"):
            continue
        m = DATE.search(cells[0])
        if not m or m.group(2) not in MONTHS:
            print(f"  skipped key date with an unreadable date: {cells[0]!r}")
            continue
        text = cells[1].replace("\\~", "~")
        unverified = "(unverified)" in text
        text = re.sub(r"\s*\*?\(unverified\)\*?", "", text).replace("*", "").strip()
        types = [t.replace("Fin_Sanctions", "Fin/Sanctions").strip() for t in cells[2].replace("Fin/Sanctions", "Fin_Sanctions").split("/")]
        events.append({"date": f"{year}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}", "event": text,
                       "types": [t for t in types if t in TYPES], "unverified": unverified})
    return sorted(events, key=lambda e: e["date"])


def load_ai_gpr(path: Path) -> dict | None:
    """{month, us_to_china, china_to_us} from download_ai_gpr.py, or None when the file is missing."""
    if not path.exists():
        return None
    return pd.read_csv(path)[["month", "us_to_china", "china_to_us"]].to_dict(orient="list")


def load(path: Path, key: str) -> dict:
    df = pd.read_csv(path).sort_values(key)
    missing = [c for c in [key, *COLS] if c not in df]
    if missing:
        raise SystemExit(f"{path} lacks {missing}: rerun scripts/sanction_risk_aggregates.py.")
    keep = [*COLS, *(SCORE_COLS if all(c in df for c in SCORE_COLS) else []), *(EXT_COLS if all(c in df for c in EXT_COLS) else [])]
    out = df[[key, *keep]].round(6).to_dict(orient="list")  # rounding keeps the daily series small
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--monthly", type=Path, default=PROC / "sanction_risk_monthly.csv")
    p.add_argument("--weekly", type=Path, default=PROC / "sanction_risk_weekly.csv", help="enables the Monthly/Weekly toggle; skipped if missing")
    p.add_argument("--daily", type=Path, default=PROC / "sanction_risk_daily.csv", help="enables the Daily view; skipped if missing")
    p.add_argument("--scores", type=Path, default=PROC / "sanction_risk_scores.csv", help="only to report how many articles were scored")
    p.add_argument("--events", type=Path, default=Path("docs/US–China relations key dates (2017–2025).md"),
                   help="key dates (markdown tables, one section per month); skipped if missing")
    p.add_argument("--ai-gpr", type=Path, default=Path("reference/ai_gpr_us_china_monthly.csv"),
                   help="US-China AI-GPR to compare with; the comparison is hidden if missing")
    p.add_argument("--lambda-third", type=float, default=0.5, help="initial weight of third-country-lesson articles")
    p.add_argument("--out", type=Path, default=Path("docs/sanction_risk_dashboard.html"))
    a = p.parse_args()
    if not a.monthly.exists():
        raise SystemExit(f"{a.monthly} not found: run scripts/sanction_risk_aggregates.py first.")
    monthly = load(a.monthly, "month")
    weekly = load(a.weekly, "week_start") if a.weekly.exists() else None
    daily = load(a.daily, "date") if a.daily.exists() else None
    scored = len(pd.read_csv(a.scores, usecols=["article_id"])) if a.scores.exists() else 0
    events = parse_events(a.events) if a.events.exists() else []
    if not events:
        print(f"No key dates read from {a.events}: the dashboard shows none")
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__DATA__", json.dumps(monthly)).replace("__WEEKLY__", json.dumps(weekly)).replace("__DAILY__", json.dumps(daily))
            .replace("__AIGPR__", json.dumps(load_ai_gpr(a.ai_gpr)))
            .replace("__EVENTS__", json.dumps(events, ensure_ascii=False))
            .replace("__META__", json.dumps({"scored": scored, "lambda": a.lambda_third, "score": "S_scale" in monthly, "ext": "S_ext_scale" in monthly})))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"Wrote {a.out} ({len(monthly['month'])} months{', weekly view enabled' if weekly else ''}{', daily view enabled' if daily else ''}{', bin-score index S' if 'S_scale' in monthly else ', no bin-score index (run grade_sanction_risk.py and the aggregates with --grades)'}; {scored} scored articles; {len(events)} key dates)")


if __name__ == "__main__":
    main()
