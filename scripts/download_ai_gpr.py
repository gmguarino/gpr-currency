"""Download the US-China series of the AI-GPR index (Iacoviello and Tong) for comparison with R^US.

Source: https://www.matteoiacoviello.com/ai_gpr.html (CC BY; cite Iacoviello, Matteo and Jonathan Tong (2026), "The AI-GPR
Index: Measuring Geopolitical Risk using Artificial Intelligence"). The bilateral file is monthly and directed
(initiator|respondent); it is scaled so that the overall index has mean 100 over 1985-2019.

Writes reference/ai_gpr_us_china_monthly.csv (committed): month, us_to_china (column "USA|China"), china_to_us.

Usage: uv run python scripts/download_ai_gpr.py [--start 2010-01]
"""

import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://www.matteoiacoviello.com/ai_gpr_files/ai_gpr_bilateral_monthly.csv"
COLUMNS = {"USA|China": "us_to_china", "China|USA": "china_to_us"}


def extract(raw: pd.DataFrame, start: str) -> pd.DataFrame:
    """The two US-China directions from the bilateral file, one row per month from ``start``."""
    out = raw.rename(columns={"Date": "month", **COLUMNS})[["month", *COLUMNS.values()]].copy()
    out["month"] = out["month"].astype(str).str[:7]
    return out[out["month"] >= start].sort_values("month").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=URL)
    ap.add_argument("--start", default="2010-01")
    ap.add_argument("--out", type=Path, default=Path("reference/ai_gpr_us_china_monthly.csv"))
    a = ap.parse_args()
    req = urllib.request.Request(a.url, headers={"User-Agent": "gpr-currency"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = pd.read_csv(io.BytesIO(resp.read()), encoding="utf-8-sig", usecols=["Date", *COLUMNS])
    out = extract(raw, a.start)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"Wrote {a.out} ({len(out)} months, {out['month'].iloc[0]} to {out['month'].iloc[-1]})")


if __name__ == "__main__":
    main()
