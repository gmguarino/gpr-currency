"""Stage 1 of the GPR index: keep the USA-mentioning articles that also contain a risk keyword.

For every article that mentions the USA (any tracked entity) it looks for risk keywords (gpr_common.RISK_KEYWORDS)
and keeps the article as a candidate for LLM scoring if a risk keyword occurs within --proximity characters of a
USA mention (the Caldara-Iacoviello proximity rule; --proximity 0 accepts a keyword anywhere in the article).
Articles that are not candidates are not sent to the model and count as a score of 0.

Writes, in data/processed/:
  gpr_candidates.csv   every USA-mentioning article: article_id, date, risk_any, risk_near, risk_categories,
                       risk_keywords, candidate (so you can compare proximity settings without a rerun)
  gpr_inputs.jsonl     one line per candidate: id, date, title, excerpt (input of score_gpr.py)
  gpr_recall_sample.jsonl   with --recall-sample N: N random USA-mentioning NON-candidates, to score with
                       score_gpr.py --inputs ... --out ... and check how much risk the filter misses

Usage: uv run python scripts/gpr_candidates.py [--proximity 100] [--recall-sample 200]
"""

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path

from gpr_common import RISK_ALL, risk_hits
from usa_mentions import ENTITIES, iter_articles, mention_window

WINDOW_PATTERNS = [*ENTITIES.values(), RISK_ALL]  # the excerpt covers USA mentions and risk keywords


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--proximity", type=int, default=100,
                   help="risk keyword must lie within this many characters of a USA mention; 0 = anywhere in the article")
    p.add_argument("--context", type=int, default=1, help="sentences kept around the mentions")
    p.add_argument("--max-chars", type=int, default=2000, help="cap on the excerpt length")
    p.add_argument("--recall-sample", type=int, default=0, help="also write N random non-candidates for a recall check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates", type=Path, default=Path("data/processed/gpr_candidates.csv"))
    p.add_argument("--inputs", type=Path, default=Path("data/processed/gpr_inputs.jsonl"))
    p.add_argument("--recall-out", type=Path, default=Path("data/processed/gpr_recall_sample.jsonl"))
    a = p.parse_args()

    a.candidates.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    reservoir: list[dict] = []
    n_usa = n_any = n_near = n_cand = n_non = 0
    with a.candidates.open("w", newline="", encoding="utf-8") as fc, a.inputs.open("w", encoding="utf-8") as fi:
        w = csv.writer(fc)
        w.writerow(["article_id", "date", "risk_any", "risk_near", "risk_categories", "risk_keywords", "candidate"])
        for art in iter_articles(a.raw_dir):
            content = unicodedata.normalize("NFKC", f"{art['title']}\n{art['text']}")
            usa_spans = [m.span() for pat in ENTITIES.values() for m in pat.finditer(content)]
            if not usa_spans:
                continue
            n_usa += 1
            r = risk_hits(content, usa_spans, a.proximity or len(content))
            cand = r["near"] if a.proximity else r["any"]
            n_any += r["any"]
            n_near += r["near"]
            w.writerow([art["id"], art["date"], r["any"], r["near"], ";".join(r["categories"]),
                        ";".join(r["keywords"]), cand])
            if cand:
                n_cand += 1
                fi.write(json.dumps({
                    "id": art["id"], "date": art["date"], "title": art["title"],
                    "excerpt": mention_window(art["text"], a.context, a.max_chars, WINDOW_PATTERNS),
                }, ensure_ascii=False) + "\n")
            elif a.recall_sample:
                n_non += 1
                row = {"id": art["id"], "date": art["date"], "title": art["title"],
                       "excerpt": mention_window(art["text"], a.context, a.max_chars)}
                if len(reservoir) < a.recall_sample:  # reservoir sampling: uniform without knowing the total
                    reservoir.append(row)
                elif (j := rng.randrange(n_non)) < a.recall_sample:
                    reservoir[j] = row
    print(f"{n_usa} USA-mentioning articles; risk keyword anywhere: {n_any} ({n_any / n_usa:.1%}), "
          f"within {a.proximity or 'any'} chars of a USA mention: {n_near} ({n_near / n_usa:.1%})")
    print(f"{n_cand} candidates for the LLM ({n_cand / n_usa:.1%}); wrote {a.candidates} and {a.inputs}")
    if a.recall_sample:
        with a.recall_out.open("w", encoding="utf-8") as f:
            for row in reservoir:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(reservoir)} random non-candidates to {a.recall_out} (score them with score_gpr.py "
              f"--inputs {a.recall_out} --out data/processed/gpr_recall_scores.jsonl)")


if __name__ == "__main__":
    main()
