"""Stage 1 of R^US: keep the articles that mention a sanctioner and contain a sanction keyword (no proximity rule).

An article is a candidate if it mentions the USA (any tracked entity of usa_mentions.ENTITIES), the EU or the West
(sanction_risk_common.SANCTIONER_ALIASES) AND contains a sanction keyword anywhere (sanctions, tariffs, export controls,
asset freezes, SWIFT, blacklists, delisting...; sanction_risk_common.sanction_keywords). The model then decides the relevance.
Independent of gpr_candidates.py (the GPR pipeline and its proximity rule are untouched).

Writes, in data/processed/:
  sanction_risk_candidates.csv   every article with a sanctioner mention: article_id, date, sanctioners, sanction_keywords, candidate
  sanction_risk_inputs.jsonl     one line per candidate: id, date, title, excerpt (input of score_sanction_risk.py)
  sanction_risk_recall_sample.jsonl   with --recall-sample N: N random sanctioner-mentioning NON-candidates, to score as a recall check

Usage: uv run python scripts/sanction_risk_candidates.py [--recall-sample 300]
"""

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path

from sanction_risk_common import SANCTION_ALL, SANCTIONER_PATTERNS
from usa_mentions import ENTITIES, iter_articles, mention_window

SANCTIONERS = {"usa": None, **SANCTIONER_PATTERNS}  # usa = any tracked USA entity
WINDOW_PATTERNS = [*ENTITIES.values(), *SANCTIONER_PATTERNS.values(), SANCTION_ALL]  # the excerpt covers mentions and keywords


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--context", type=int, default=1, help="sentences kept around the mentions")
    p.add_argument("--max-chars", type=int, default=2000, help="cap on the excerpt length")
    p.add_argument("--recall-sample", type=int, default=0, help="also write N random non-candidates for a recall check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates", type=Path, default=Path("data/processed/sanction_risk_candidates.csv"))
    p.add_argument("--inputs", type=Path, default=Path("data/processed/sanction_risk_inputs.jsonl"))
    p.add_argument("--recall-out", type=Path, default=Path("data/processed/sanction_risk_recall_sample.jsonl"))
    a = p.parse_args()

    a.candidates.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    reservoir: list[dict] = []
    n_articles = n_sanctioner = n_keyword = n_cand = n_non = 0
    by_sanctioner = dict.fromkeys(SANCTIONERS, 0)
    with a.candidates.open("w", newline="", encoding="utf-8") as fc, a.inputs.open("w", encoding="utf-8") as fi:
        w = csv.writer(fc)
        w.writerow(["article_id", "date", "sanctioners", "sanction_keywords", "candidate"])
        for art in iter_articles(a.raw_dir):
            n_articles += 1
            content = unicodedata.normalize("NFKC", f"{art['title']}\n{art['text']}")
            who = ["usa"] if any(pat.search(content) for pat in ENTITIES.values()) else []
            who += [k for k, pat in SANCTIONER_PATTERNS.items() if pat.search(content)]
            kws = sorted({m.group() for m in SANCTION_ALL.finditer(content)})
            n_keyword += bool(kws)
            if not who:
                continue
            n_sanctioner += 1
            for k in who:
                by_sanctioner[k] += 1
            cand = bool(kws)
            w.writerow([art["id"], art["date"], ";".join(who), ";".join(kws), cand])
            if cand:
                n_cand += 1
                fi.write(json.dumps({
                    "id": art["id"], "date": art["date"], "title": art["title"],
                    "excerpt": mention_window(art["text"], a.context, a.max_chars, WINDOW_PATTERNS),
                }, ensure_ascii=False) + "\n")
            elif a.recall_sample:
                n_non += 1
                row = {"id": art["id"], "date": art["date"], "title": art["title"],
                       "excerpt": mention_window(art["text"], a.context, a.max_chars, WINDOW_PATTERNS)}
                if len(reservoir) < a.recall_sample:  # reservoir sampling: uniform without knowing the total
                    reservoir.append(row)
                elif (j := rng.randrange(n_non)) < a.recall_sample:
                    reservoir[j] = row
    print(f"{n_articles} articles; {n_sanctioner} mention a sanctioner ({by_sanctioner}); "
          f"{n_keyword} contain a sanction keyword (with or without a sanctioner)")
    print(f"{n_cand} candidates for the LLM; wrote {a.candidates} and {a.inputs}")
    if a.recall_sample:
        with a.recall_out.open("w", encoding="utf-8") as f:
            for row in reservoir:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(reservoir)} random non-candidates to {a.recall_out} (score them with score_sanction_risk.py "
              f"--inputs {a.recall_out} --out data/processed/sanction_risk_recall_scores.jsonl "
              f"--csv-out data/processed/sanction_risk_recall_scores.csv)")


if __name__ == "__main__":
    main()
