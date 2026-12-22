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

Bin-score index (with --grades, the output of grade_sanction_risk.py): every relevant article has a score s in [0, 1] (0 when not graded),
  S = S_scale x sum s / |D|, as eq. (1) of Iacoviello and Tong (2026) for the AI-GPR: S_scale = 1 / S-bar with S-bar the mean of the
  *daily* sum s / |D| over the base period (--base, default 2010-2019), so the daily index averages 100 over the base years (the
  monthly and weekly indexes use the same constant and average about 100; the monthly CSV is used when there is no daily one).
The additive sum_score, sum_score_nt (tariff-only articles score 0) and sum_score_fin (articles with a financial type) are written
too, with the constant S_scale, so the dashboard recomputes S over any window.
Extensive margin (the robustness check of the AI-GPR paper): n_score_high (articles scoring at least --high, default 0.6 = bins 4-5),
n_score_high_nt and S_ext = S_ext_scale x n_score_high / |D|, scaled like S (daily mean 100 over the base period) by S_ext_scale. No kappa, lambda or grid enters S.

Usage: uv run python scripts/sanction_risk_aggregates.py [--kappa 1] [--lambda-third 0.5] [--no-scope] [--no-tone]
                                                          [--grades data/processed/sanction_risk_grades.csv] [--base 2010 2019]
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


def prepare(df: pd.DataFrame, use_scope: bool = True, use_tone: bool = True, grades: pd.Series | None = None, high: float = 0.6) -> pd.DataFrame:
    """Keep the articles that enter R^US and add their tau, tau*v, tau*c and financial counterparts (lambda not applied).

    Third-country lessons carry tau x m (lesson grid), so the dashboard's lambda stays a global scale. Results scored before
    srus-v2 have no tone / link columns: c and m are then 1 (the old index).
    ``grades`` (score indexed by article_id) adds the bin scores ``score``, ``score_nt`` and ``score_fin``; a relevant article
    without a grade scores 0.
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
    if grades is not None:
        d["score"] = d["article_id"].map(grades).fillna(0.0)
        d["score_nt"] = np.where(d["tariff_only"], 0.0, d["score"])
        d["score_fin"] = np.where(np.array(vf) > 0, d["score"], 0.0)
        d["high"] = (d["score"] >= high - 1e-9).astype(float)  # extensive margin: the article counts 1 when it scores at least ``high``
        d["high_nt"] = np.where(d["tariff_only"], 0.0, d["high"])
    return d


def score_scale(frame: pd.DataFrame, base: tuple[int, int], col: str = "sum_score") -> float:
    """100 / S-bar, S-bar = mean over the base years of sum_score / articles_total per period (days when it is the daily frame,
    as in the AI-GPR; periods without any article are skipped). The index of that frame then averages 100 over the base years."""
    s = frame[col] / frame["articles_total"].where(frame["articles_total"] > 0)
    years = pd.Series(s.index.str[:4].astype(int), index=s.index)
    m = s[(years >= base[0]) & (years <= base[1])].mean()
    if not m or m != m:
        raise SystemExit(f"No graded score in the base period {base[0]}-{base[1]}: cannot scale S.")
    return 100.0 / m


def aggregate(d: pd.DataFrame, key: str, totals: pd.Series, kappa: float = 1.0, lam: float = 0.5, scale: float | None = None,
              scale_ext: float | None = None) -> pd.DataFrame:
    """Per-period sums and ratios. ``d`` comes from ``prepare``; ``totals`` is articles_total indexed by period.

    ``scale`` (S_scale from ``score_scale``) turns the bin-score sums into the index S, ``scale_ext`` the counts of high-scoring articles
    into the extensive-margin index S_ext; without them only the sums are written."""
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
    if "score" in d:  # bin-score sums (no direct / lesson split: there is no lambda)
        for name, col in (("sum_score", "score"), ("sum_score_nt", "score_nt"), ("sum_score_fin", "score_fin")):
            out[name] = d.groupby(key)[col].sum()
        for name, col in (("n_score_high", "high"), ("n_score_high_nt", "high_nt")):
            out[name] = d.groupby(key)[col].sum()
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
    if scale is not None and "sum_score" in out:
        pos = out["articles_total"].where(out["articles_total"] > 0)
        out["S_scale"] = scale
        for sfx in ("", "_nt", "_fin"):
            out[f"S{sfx}"] = (scale * out[f"sum_score{sfx}"] / pos).fillna(0)
    if scale_ext is not None and "n_score_high" in out:
        pos = out["articles_total"].where(out["articles_total"] > 0)
        out["S_ext_scale"] = scale_ext
        for sfx in ("", "_nt"):
            out[f"S_ext{sfx}"] = (scale_ext * out[f"n_score_high{sfx}"] / pos).fillna(0)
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
    ap.add_argument("--grades", type=Path, default=PROC / "sanction_risk_grades.csv",
                    help="bin scores from grade_sanction_risk.py (adds the S columns; skipped if the file is missing)")
    ap.add_argument("--base", type=int, nargs=2, default=(2010, 2019), metavar=("FROM", "TO"),
                    help="years over which the mean daily S is set to 100")
    ap.add_argument("--high", type=float, default=0.6, help="score from which an article counts in the extensive-margin index S_ext")
    a = ap.parse_args()
    for path in (a.scores, a.monthly):
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/score_sanction_risk.py / monthly_usa_mentions.py first.")
    grades = pd.read_csv(a.grades).set_index("article_id")["score"] if a.grades.exists() else None
    d = prepare(pd.read_csv(a.scores), use_scope=not a.no_scope, use_tone=not a.no_tone, grades=grades, high=a.high)
    d["month"] = d["date"].str[:7]
    d["week_start"] = week_start(d["date"])
    scale = scale_ext = None
    if grades is not None:
        n_missing = int((~d["article_id"].isin(grades.index)).sum())
        if n_missing:
            print(f"Warning: {n_missing} relevant articles have no grade (counted as 0): run grade_sanction_risk.py again.")
        if a.daily.exists():  # S-bar from the daily series, as in the AI-GPR (eq. 1)
            frame = aggregate(d, "date", pd.read_csv(a.daily).set_index("date")["articles_total"], a.kappa, a.lambda_third)
        else:
            frame = aggregate(d, "month", pd.read_csv(a.monthly).set_index("month")["articles_total"], a.kappa, a.lambda_third)
        scale, scale_ext = score_scale(frame, tuple(a.base)), score_scale(frame.assign(sum_score=frame["n_score_high"]), tuple(a.base))
    else:
        print(f"{a.grades} not found: the bin-score index S is not written (run scripts/grade_sanction_risk.py).")
    monthly = aggregate(d, "month", pd.read_csv(a.monthly).set_index("month")["articles_total"], a.kappa, a.lambda_third, scale, scale_ext)
    monthly.to_csv(a.monthly_out)
    msg = f"{len(d)} relevant articles (lambda {a.lambda_third}, kappa {a.kappa}{f', S_scale {scale:.2f}' if scale else ''}). Wrote {a.monthly_out} ({len(monthly)} months)"
    if a.weekly.exists():
        weekly = aggregate(d, "week_start", pd.read_csv(a.weekly).set_index("week_start")["articles_total"], a.kappa, a.lambda_third, scale, scale_ext)
        weekly.to_csv(a.weekly_out)
        msg += f", {a.weekly_out} ({len(weekly)} weeks)"
    if a.daily.exists():
        daily = aggregate(d, "date", pd.read_csv(a.daily).set_index("date")["articles_total"], a.kappa, a.lambda_third, scale, scale_ext)
        daily.to_csv(a.daily_out)
        msg += f", {a.daily_out} ({len(daily)} days)"
    print(msg)


if __name__ == "__main__":
    main()
