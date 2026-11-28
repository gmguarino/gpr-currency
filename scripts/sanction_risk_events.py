"""Eyeball check of R^US: R and R^fin around the dated events of reference/sanctions_events.csv and the 2022 Russia freeze.

Prints, for each event, the months from 2 before to 2 after, and the correlation of R with the GPR-pipeline sanction index
(sanction_sum / articles_total from gpr_monthly.csv) when that file exists.

Usage: uv run python scripts/sanction_risk_events.py [--months 2]
"""

import argparse
from pathlib import Path

import pandas as pd

PROC = Path("data/processed")


def window(df: pd.DataFrame, centre: str, months: int) -> pd.DataFrame:
    c = pd.Period(centre[:7], "M")
    keys = [str(c + k) for k in range(-months, months + 1)]
    return df.reindex(keys)[["n_relevant", "F", "I", "R", "R_fin"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--monthly", type=Path, default=PROC / "sanction_risk_monthly.csv")
    ap.add_argument("--events", type=Path, default=Path("reference/sanctions_events.csv"))
    ap.add_argument("--gpr-monthly", type=Path, default=PROC / "gpr_monthly.csv")
    ap.add_argument("--articles", type=Path, default=PROC / "usa_mentions_monthly.csv")
    ap.add_argument("--months", type=int, default=2)
    a = ap.parse_args()
    if not a.monthly.exists():
        raise SystemExit(f"{a.monthly} not found: run scripts/sanction_risk_aggregates.py first.")
    r = pd.read_csv(a.monthly).set_index("month")
    r = r.rename(columns={"R_fin": "R_fin"})
    pd.options.display.float_format = "{:.4f}".format
    pd.options.display.width = 120
    events = [("2022-02-28", "Russia reserve freeze (SWIFT cut-off, central bank assets), Feb-Mar 2022")]
    if a.events.exists():
        ev = pd.read_csv(a.events)
        events += list(zip(ev["date"], ev["description"].str.slice(0, 90)))
    for date, desc in events:
        print(f"\n{date}  {desc}")
        print(window(r, date, a.months).to_string())
    if a.gpr_monthly.exists() and a.articles.exists():
        g = pd.read_csv(a.gpr_monthly).set_index("month")
        tot = pd.read_csv(a.articles).set_index("month")["articles_total"]
        gi = (g["sanction_sum"] / tot).dropna()
        j = pd.concat([r["R"], gi.rename("gpr_sanction")], axis=1, join="inner").dropna()
        if len(j) > 2:
            print(f"\nCorrelation of R with the GPR-pipeline sanction index over {len(j)} months: "
                  f"Pearson {j['R'].corr(j['gpr_sanction']):.3f}, Spearman {j['R'].corr(j['gpr_sanction'], method='spearman'):.3f}")


if __name__ == "__main__":
    main()
