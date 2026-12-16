"""Aggregate the per-article R^US classifications by month, by week and by day (nothing is rescored, no model needed).

Reads data/processed/sanction_risk_scores.csv and usa_mentions_monthly.csv / _weekly.csv / _daily.csv (for articles_total = |D_t|)
and writes sanction_risk_monthly.csv, sanction_risk_weekly.csv and sanction_risk_daily.csv. See sanction_risk_common.py for the definition:
  tau = threat/3 (x lambda for third-country-lesson articles), v = max type weight x scope multiplier
  F = sum tau / |D|,  I = sum tau v / sum tau,  Fc = sum tau c / |D|,  P = 1 - exp(-kappa Fc),  R = P x I
  c = TONE_REACH_C[tone][future_reach] (article tone x how widely the measure could spread across China) and, for
  third-country lessons, tau x m with m = LESSON_GRID[china_link][transferability]: both grids live in sanction_risk_common.py   (and the same, financial types only: *_fin, and without tariffs: *_nt)
Relevant articles count when their target is china/china_camp or they are third-country lessons; Chinese counter-sanctions
(target none) are excluded.

Tariffs: every figure also exists without tariffs (*_nt): articles whose only measure type is "tariff" drop out and the tariff
type no longer counts towards the severity of the others. The dashboard toggles between the two.

Window-additive columns are written (n_relevant, n_threat0..3, sum_tau_*, sum_tau_v_*, articles_total) so rolling
averages stay exact (ratio of window sums). The *_direct / *_lesson split lets you change lambda from the CSV:
sum_tau = sum_tau_direct + lambda x sum_tau_lesson (same for the other sums). Weeks start on Monday. Daily rows are very sparse (most days have no relevant article): use the dashboard's 30-day average.

Usage: uv run python scripts/sanction_risk_aggregates.py [--kappa 1] [--lambda-third 0.5] [--no-scope] [--no-tone]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sanction_risk_common import DIRECT_TARGETS, fin_severity, lesson_mult, reach_coef, severity, tau
from weekly_aggregates import week_start

PROC = Path("data/processed")
SUMS = ["sum_tau", "sum_tau_v", "sum_tau_fin", "sum_tau_v_fin", "sum_tau_nt", "sum_tau_v_nt",
        "sum_tau_c", "sum_tau_c_fin", "sum_tau_c_nt"]


def prepare(df: pd.DataFrame, use_scope: bool = True, use_tone: bool = True) -> pd.DataFrame:
    """Keep the articles that enter R^US and add their tau, tau*v, tau*c and financial counterparts (lambda not applied).

    Third-country lessons carry tau x m (lesson grid), so the dashboard's lambda stays a global scale. Results scored before
    srus-v2 have no tone / link columns: c and m are then 1 (the old index).
    """
    d = df.copy()
    d["types"] = d["types"].fillna("").apply(lambda s: [t for t in str(s).split(";") if t])
    d["scope"] = d["scope"].where(d["scope"].notna(), None)
    for c in ("relevant", "third_country_lesson"):
        d[c] = d[c].astype(str).str.lower().eq("true")
    d = d[d["relevant"] & (d["target"].isin(DIRECT_TARGETS) | d["third_country_lesson"])].copy()
    for col in ("tone", "future_reach", "china_link", "transferability"):
        if col not in d:
            d[col] = None
    m = np.where(d["third_country_lesson"], [lesson_mult(a, b, use_tone) for a, b in zip(d["china_link"], d["transferability"])], 1.0)
    d["tau"] = d["threat"].astype(int).map(tau) * m
    c = np.array([reach_coef(a, b, use_tone) for a, b in zip(d["tone"], d["future_reach"])])
    v = [severity(t, s, use_scope) for t, s in zip(d["types"], d["scope"])]
    vf = [fin_severity(t, s, use_scope) for t, s in zip(d["types"], d["scope"])]
    d["tau_v"] = d["tau"] * v
    d["tau_fin"] = np.where(np.array(vf) > 0, d["tau"], 0.0)
    d["tau_v_fin"] = d["tau"] * vf
    # Without tariffs: articles whose only measure type is a tariff drop out; elsewhere the tariff type no longer counts.
    d["tariff_only"] = [bool(t) and all(x == "tariff" for x in t) for t in d["types"]]
    vn = [severity([x for x in t if x != "tariff"], s, use_scope) for t, s in zip(d["types"], d["scope"])]
    d["tau_nt"] = np.where(d["tariff_only"], 0.0, d["tau"])
    d["tau_v_nt"] = d["tau_nt"] * vn
    d["tau_c"], d["tau_c_fin"], d["tau_c_nt"] = d["tau"] * c, d["tau_fin"] * c, d["tau_nt"] * c
    return d


def aggregate(d: pd.DataFrame, key: str, totals: pd.Series, kappa: float = 1.0, lam: float = 0.5) -> pd.DataFrame:
    """Per-period sums and ratios. ``d`` comes from ``prepare``; ``totals`` is articles_total indexed by period."""
    out = pd.DataFrame(index=totals.index)
    out.index.name = key
    out["articles_total"] = totals
    out["n_relevant"] = d.groupby(key).size()
    for k in range(4):
        out[f"n_threat{k}"] = d[d["threat"] == k].groupby(key).size()
    nt = d[~d["tariff_only"]]  # the same counts without tariff-only articles (*_nt)
    out["n_relevant_nt"] = nt.groupby(key).size()
    for k in range(4):
        out[f"n_threat{k}_nt"] = nt[nt["threat"] == k].groupby(key).size()
    for part, mask in (("direct", ~d["third_country_lesson"]), ("lesson", d["third_country_lesson"])):
        g = d[mask].groupby(key)
        for name, col in (("sum_tau", "tau"), ("sum_tau_v", "tau_v"), ("sum_tau_fin", "tau_fin"), ("sum_tau_v_fin", "tau_v_fin"),
                           ("sum_tau_nt", "tau_nt"), ("sum_tau_v_nt", "tau_v_nt"),
                           ("sum_tau_c", "tau_c"), ("sum_tau_c_fin", "tau_c_fin"), ("sum_tau_c_nt", "tau_c_nt")):
            out[f"{name}_{part}"] = g[col].sum()
    out = out.fillna(0)
    for s in SUMS:
        out[s] = out[f"{s}_direct"] + lam * out[f"{s}_lesson"]
    for suffix in ("", "_fin", "_nt"):
        tau_sum, tv_sum = out[f"sum_tau{suffix}"], out[f"sum_tau_v{suffix}"]
        f = (tau_sum / out["articles_total"].where(out["articles_total"] > 0)).fillna(0)  # a day without any article has F = 0
        i = tv_sum / tau_sum.where(tau_sum > 0)  # NaN when no threat in the period
        fc = (out[f"sum_tau_c{suffix}"] / out["articles_total"].where(out["articles_total"] > 0)).fillna(0)  # tone-weighted F
        p = 1 - np.exp(-kappa * fc)
        out[f"F{suffix}"], out[f"Fc{suffix}"], out[f"I{suffix}"], out[f"P{suffix}"], out[f"R{suffix}"] = f, fc, i, p, p * i
    int_cols = ["articles_total", "n_relevant", "n_relevant_nt", *(f"n_threat{k}{x}" for x in ("", "_nt") for k in range(4))]
    out[int_cols] = out[int_cols].astype(int)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=PROC / "sanction_risk_scores.csv")
    ap.add_argument("--monthly", type=Path, default=PROC / "usa_mentions_monthly.csv", help="article counts (articles_total)")
    ap.add_argument("--weekly", type=Path, default=PROC / "usa_mentions_weekly.csv")
    ap.add_argument("--daily", type=Path, default=PROC / "usa_mentions_daily.csv")
    ap.add_argument("--monthly-out", type=Path, default=PROC / "sanction_risk_monthly.csv")
    ap.add_argument("--weekly-out", type=Path, default=PROC / "sanction_risk_weekly.csv")
    ap.add_argument("--daily-out", type=Path, default=PROC / "sanction_risk_daily.csv")
    ap.add_argument("--kappa", type=float, default=1.0, help="P = 1 - exp(-kappa F)")
    ap.add_argument("--lambda-third", type=float, default=0.5, help="weight of third-country-lesson articles")
    ap.add_argument("--no-scope", action="store_true", help="ignore the scope multiplier (v = type weight)")
    ap.add_argument("--no-tone", action="store_true", help="ignore the tone and lesson grids (c = 1, m = 1: the srus-v1 index)")
    a = ap.parse_args()
    for path in (a.scores, a.monthly):
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/score_sanction_risk.py / monthly_usa_mentions.py first.")
    d = prepare(pd.read_csv(a.scores), use_scope=not a.no_scope, use_tone=not a.no_tone)
    d["month"] = d["date"].str[:7]
    d["week_start"] = week_start(d["date"])
    monthly = aggregate(d, "month", pd.read_csv(a.monthly).set_index("month")["articles_total"], a.kappa, a.lambda_third)
    monthly.to_csv(a.monthly_out)
    msg = f"{len(d)} relevant articles (lambda {a.lambda_third}, kappa {a.kappa}). Wrote {a.monthly_out} ({len(monthly)} months)"
    if a.weekly.exists():
        weekly = aggregate(d, "week_start", pd.read_csv(a.weekly).set_index("week_start")["articles_total"], a.kappa, a.lambda_third)
        weekly.to_csv(a.weekly_out)
        msg += f", {a.weekly_out} ({len(weekly)} weeks)"
    if a.daily.exists():
        daily = aggregate(d, "date", pd.read_csv(a.daily).set_index("date")["articles_total"], a.kappa, a.lambda_third)
        daily.to_csv(a.daily_out)
        msg += f", {a.daily_out} ({len(daily)} days)"
    print(msg)


if __name__ == "__main__":
    main()
