"""Hand-labelling sample for validating the R^US classifier, and the evaluation of the labels.

1. uv run python scripts/sanction_risk_label_sample.py            # writes data/processed/sanction_risk_label_sample.csv
   Stratified random sample (default 400, fixed seed) of the scored articles, strata = relevant x threat level, with
   blank columns relevant / threat / types / scope / tone / future_reach / score_bin to fill in by hand (relevant: true/false;
   threat 0-3; types: ';'-separated from the type list; scope: firm/sector/economy; tone: dismissive/neutral/warning/
   alarmed; future_reach: firm/sector/economy; score_bin: 1-5 = the bin 0-0.2 ... 0.8-1.0 of the sanction-risk scale you would
   give the article, see GRADE_RUBRIC). Model answers are withheld to avoid anchoring.
2. fill the CSV in (relevant = false rows need no other field)
3. uv run python scripts/sanction_risk_label_sample.py --evaluate
   Agreement with the model: accuracy of relevant, accuracy / Cohen's kappa (plain and quadratic-weighted) of threat,
   per-type precision / recall, scope, tone (also quadratic-weighted kappa) and future_reach accuracy (on articles both call relevant
   and the hand label is filled in; needs scores from srus-v2). With --grades (grade_sanction_risk.py output) also the bin of the
   model's 0-1 score against score_bin: accuracy, within one bin, quadratic-weighted kappa and Spearman.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sanction_risk_common import TONES, TYPES, score_bin

PROC = Path("data/processed")
LABELS = ["relevant", "threat", "types", "scope", "tone", "future_reach", "score_bin"]


def stratified_sample(scores: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample ~n rows, proportional to the strata (relevant x threat) but at least min(size, 10) from each non-empty one."""
    s = scores.copy()
    s["stratum"] = np.where(s["relevant"], "rel" + s["threat"].astype(str), "irrelevant")
    sizes = s["stratum"].value_counts()
    quota = {k: min(int(v), max(10, round(n * v / len(s)))) for k, v in sizes.items()}
    parts = [g.sample(quota[k], random_state=seed) for k, g in s.groupby("stratum")]
    return pd.concat(parts).sort_values("article_id")


def cohen_kappa(a: pd.Series, b: pd.Series, weights: str | None = None) -> float:
    """Cohen's kappa between two integer label series (weights: None or 'quadratic')."""
    labels = sorted(set(a) | set(b))
    idx = {v: i for i, v in enumerate(labels)}
    k = len(labels)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    exp = np.outer(m.sum(1), m.sum(0)) / n
    w = np.zeros((k, k)) if weights is None else None
    if weights is None:
        w = 1 - np.eye(k)
    else:
        w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max((k - 1) ** 2, 1)
    denom = (w * exp).sum()
    return float(1 - (w * m).sum() / denom) if denom else float("nan")


def _types(s) -> set[str]:
    return {t.strip() for t in str(s).split(";") if t.strip()} if isinstance(s, str) else set()


def evaluate_grades(both: pd.DataFrame, grades: pd.DataFrame) -> None:
    """Hand bin (1-5) against the bin of the model's 0-1 score, on the articles both call relevant."""
    if "score_bin" not in both or both["score_bin"].isna().all():
        print("score_bin: not hand-labelled, skipped")
        return
    x = both.dropna(subset=["score_bin"]).merge(grades[["article_id", "score"]], on="article_id")
    if x.empty:
        print("score_bin: none of the labelled articles has a grade yet")
        return
    hand, model = x["score_bin"].astype(int), x["score"].map(score_bin)
    print(f"score bin (n={len(x)}): accuracy {(hand == model).mean():.3f}, within one bin {((hand - model).abs() <= 1).mean():.3f}, "
          f"quadratic-weighted kappa {cohen_kappa(hand, model, 'quadratic'):.3f}, Spearman {hand.corr(x['score'], method='spearman'):.3f}")
    print("mean model score by hand bin:", x.groupby(hand)["score"].mean().round(2).to_dict())


def evaluate(sample: pd.DataFrame, scores: pd.DataFrame, grades: pd.DataFrame | None = None) -> None:
    lab = sample.dropna(subset=["relevant"]).copy()
    lab["relevant"] = lab["relevant"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
    m = lab.merge(scores, on="article_id", suffixes=("_hand", "_model"))
    if m.empty:
        raise SystemExit("No labelled rows: fill in the 'relevant' column first.")
    print(f"{len(m)} labelled articles")
    rel_acc = (m["relevant_hand"] == m["relevant_model"]).mean()
    tp = (m["relevant_hand"] & m["relevant_model"]).sum()
    print(f"relevant: accuracy {rel_acc:.3f}, precision {tp / max(m['relevant_model'].sum(), 1):.3f}, "
          f"recall {tp / max(m['relevant_hand'].sum(), 1):.3f}, kappa {cohen_kappa(m['relevant_hand'], m['relevant_model']):.3f}")
    both = m[m["relevant_hand"] & m["relevant_model"]].copy()
    if both.empty:
        print("No article is relevant for both: nothing more to compare.")
        return
    both["threat_hand"] = both["threat_hand"].astype(int)
    print(f"threat (n={len(both)}): accuracy {(both['threat_hand'] == both['threat_model']).mean():.3f}, "
          f"kappa {cohen_kappa(both['threat_hand'], both['threat_model']):.3f}, "
          f"quadratic-weighted kappa {cohen_kappa(both['threat_hand'], both['threat_model'], 'quadratic'):.3f}")
    print("scope: accuracy", f"{(both['scope_hand'] == both['scope_model']).mean():.3f}")
    for col in ("tone", "future_reach"):  # srus-v2 fields; skipped when not hand-labelled or not scored yet
        if f"{col}_model" not in both or both[f"{col}_hand"].isna().all():
            continue
        x = both.dropna(subset=[f"{col}_hand"])
        line = f"{col} (n={len(x)}): accuracy {(x[f'{col}_hand'] == x[f'{col}_model']).mean():.3f}"
        if col == "tone":
            a, b = x["tone_hand"].map(TONES.index), x["tone_model"].map(TONES.index)
            line += f", kappa {cohen_kappa(a, b):.3f}, quadratic-weighted kappa {cohen_kappa(a, b, 'quadratic'):.3f}"
        print(line)
    if grades is not None:
        evaluate_grades(both, grades)
    th, tm = both["types_hand"].map(_types), both["types_model"].map(_types)
    print("type            precision  recall  (hand n)")
    for t in TYPES:
        h = th.map(lambda s: t in s)
        p = tm.map(lambda s: t in s)
        tp = (h & p).sum()
        prec = tp / p.sum() if p.sum() else float("nan")
        rec = tp / h.sum() if h.sum() else float("nan")
        print(f"{t:<18}{prec:8.2f}{rec:8.2f}  ({int(h.sum())})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=PROC / "sanction_risk_scores.csv")
    ap.add_argument("--grades", type=Path, default=PROC / "sanction_risk_grades.csv", help="bin scores, used by --evaluate if present")
    ap.add_argument("--inputs", type=Path, default=PROC / "gpr_inputs.jsonl", help="excerpts")
    ap.add_argument("--sample", type=Path, default=PROC / "sanction_risk_label_sample.csv")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evaluate", action="store_true", help="compare the filled-in sample with the model scores")
    a = ap.parse_args()
    if not a.scores.exists():
        raise SystemExit(f"{a.scores} not found: run scripts/score_sanction_risk.py first.")
    scores = pd.read_csv(a.scores)
    scores["relevant"] = scores["relevant"].astype(str).str.lower().eq("true")
    scores["types"] = scores["types"].fillna("")
    if a.evaluate:
        if not a.sample.exists():
            raise SystemExit(f"{a.sample} not found: create it first (run without --evaluate).")
        evaluate(pd.read_csv(a.sample, dtype=str), scores, pd.read_csv(a.grades) if a.grades.exists() else None)
        return
    if a.sample.exists():
        raise SystemExit(f"{a.sample} already exists (it may hold your labels): move it away to draw a new sample.")
    s = stratified_sample(scores, a.n, a.seed)
    text = pd.read_json(a.inputs, lines=True).rename(columns={"id": "article_id"})[["article_id", "title", "excerpt"]]
    out = s[["article_id", "date"]].merge(text, on="article_id", how="left")
    for c in LABELS:
        out[c] = ""
    out.to_csv(a.sample, index=False)
    print(f"Wrote {a.sample} ({len(out)} articles, strata: {s['stratum'].value_counts().to_dict()}). Fill in {', '.join(LABELS)}.")


if __name__ == "__main__":
    main()
