"""Step 2 of the bin-score R^US index: grade the features extracted by step 1 on a 0-1 scale with five bins.

Takes the relevant articles of data/processed/sanction_risk_scores.csv (srus-v2 features: threat, types, scope, tone, future
reach, lesson link and transferability; no rescoring needed) and sends the feature values (not the text) with the five-bin
rubric of sanction_risk_common.py to an OpenAI-compatible chat server such as the vLLM server started by deploy/serve_vllm.sh
(reached through the SSH tunnel on localhost:8000). The model returns a score in [0, 1]: the bin comes from the rubric and it
may use the lower or upper part of the bin. Irrelevant articles are not sent: they count 0.
Resumable: every result is appended as soon as it arrives, so re-running continues where it stopped.

Writes data/processed/sanction_risk_grades.jsonl (raw) and sanction_risk_grades.csv. Aggregate with
scripts/sanction_risk_aggregates.py --grades.

Examples:
  uv run python scripts/grade_sanction_risk.py --limit 20 --wait   # smoke test, waits for the tunnel/server
  uv run python scripts/grade_sanction_risk.py --wait              # all relevant articles
  uv run python scripts/grade_sanction_risk.py --summary-only      # just rebuild the CSV and the printout
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from sanction_risk_common import (DIRECT_TARGETS, GRADE_PROMPT_VERSION as PROMPT_VERSION, SCHEMA_GRADE, SCHEMA_GRADE_SCORE_ONLY,
                                  build_grade_messages, score_bin)
from score_gpr import wait_for_server
from score_sentiment import check_prompt_version, chat_json, ensure_trailing_newline, read_jsonl

PROC = Path("data/processed")


def parse_grade(parsed: dict) -> float:
    """Validate the model's JSON and return the score; raise (KeyError/TypeError/ValueError) when malformed."""
    score = parsed["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError(f"score not a number in [0, 1]: {score!r}")
    return round(float(score), 4)


def to_grade(scores: pd.DataFrame) -> pd.DataFrame:
    """The relevant articles that enter R^US (target china/china_camp, or a third-country lesson): the ones to grade."""
    d = scores.copy()
    for c in ("relevant", "third_country_lesson"):
        d[c] = d[c].astype(str).str.lower().eq("true")
    return d[d["relevant"] & (d["target"].isin(DIRECT_TARGETS) | d["third_country_lesson"])]


def grade_one(row: dict, a: argparse.Namespace) -> dict:
    schema = SCHEMA_GRADE if a.reason else SCHEMA_GRADE_SCORE_ONLY
    fail = {"id": row["article_id"], "date": row["date"], "score": None, "model": a.model, "prompt": PROMPT_VERSION}
    parsed, resp, err = chat_json(a, build_grade_messages(row, a.reason), schema, a.max_tokens, "srus_grade")
    if parsed is None:
        return {**fail, "error": err}
    try:
        score = parse_grade(parsed)
    except (KeyError, TypeError, ValueError) as e:
        return {**fail, "error": f"{type(e).__name__}: {e}"}
    usage = resp.get("usage", {})
    return {"id": row["article_id"], "date": row["date"], "score": score, "bin": score_bin(score),
            "reason": str(parsed.get("reason", "")), "model": a.model, "prompt": PROMPT_VERSION,
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens")}


def summarise(grades_path: Path, csv_out: Path, scores_path: Path) -> None:
    rows = read_jsonl(grades_path)
    if not rows:
        print("No grades yet.")
        return
    df = pd.DataFrame(rows).drop_duplicates("id", keep="last")  # latest attempt per article wins
    done = df[df["score"].notna()].copy().sort_values("id")
    done["bin"] = done["score"].map(score_bin)
    done.rename(columns={"id": "article_id"})[["article_id", "date", "score", "bin", "reason"]].to_csv(csv_out, index=False)
    print(f"Summary: {len(done)} graded, {len(df) - len(done)} failed (re-run to retry). Wrote {csv_out}")
    print("  per bin 1-5 (0-0.2 ... 0.8-1.0):", done["bin"].value_counts().reindex(range(1, 6), fill_value=0).tolist(),
          f"| mean score {done['score'].mean():.3f}")
    if scores_path.exists():  # sanity check against the step-1 features
        feat = pd.read_csv(scores_path)
        m = done.merge(feat[["article_id", "threat", "tone"]], left_on="id", right_on="article_id", how="left")
        print("  mean score by threat level:", m.groupby("threat")["score"].mean().round(2).to_dict(),
              "| by tone:", m.groupby("tone")["score"].mean().round(2).to_dict())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="qwen", help="model name the server expects (vLLM: SERVED_MODEL_NAME)")
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY")
    p.add_argument("--concurrency", type=int, default=64, help="requests in flight (vLLM batches them)")
    p.add_argument("--limit", type=int, help="grade only the first N ungraded articles (smoke test)")
    p.add_argument("--no-reason", dest="reason", action="store_false", help="do not ask for the reason")
    p.add_argument("--max-tokens", type=int, default=None, help="default 120, or 40 with --no-reason")
    p.add_argument("--wait", type=float, nargs="?", const=30, default=None, metavar="MINUTES",
                   help="wait up to MINUTES (default 30 if given without a value) for the API to answer before grading")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--extra-body", type=json.loads, default={}, help="JSON merged into each request body")
    p.add_argument("--scores", type=Path, default=PROC / "sanction_risk_scores.csv", help="step-1 features")
    p.add_argument("--out", type=Path, default=PROC / "sanction_risk_grades.jsonl")
    p.add_argument("--csv-out", type=Path, default=PROC / "sanction_risk_grades.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 120 if a.reason else 40

    if a.summary_only:
        summarise(a.out, a.csv_out, a.scores)
        return

    if not a.scores.exists():
        raise SystemExit(f"{a.scores} not found: run scripts/score_sanction_risk.py first.")
    articles = to_grade(pd.read_csv(a.scores)).to_dict("records")
    existing = read_jsonl(a.out)
    check_prompt_version(existing, a.out, PROMPT_VERSION)
    done = {r["id"] for r in existing if r.get("score") is not None}
    todo = [x for x in articles if x["article_id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(articles)} relevant articles, {len(done)} already graded, {len(todo)} to do "
          f"(model {a.model} at {a.base_url}, {a.concurrency} concurrent)")

    if todo:
        if a.wait is not None:
            try:
                wait_for_server(a, a.wait)
            except KeyboardInterrupt:
                raise SystemExit(130)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        ensure_trailing_newline(a.out)
        t0, n_ok, n_fail, interrupted = time.perf_counter(), 0, 0, False
        pool = ThreadPoolExecutor(a.concurrency)
        futures = [pool.submit(grade_one, art, a) for art in todo]
        try:
            with a.out.open("a", encoding="utf-8") as f:
                for i, fut in enumerate(as_completed(futures), 1):
                    res = fut.result()
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()  # every result is on disk straight away
                    ok = res["score"] is not None
                    n_ok += ok
                    n_fail += not ok
                    if not ok and n_fail <= 3:
                        print(f"  failed {res['id']}: {res.get('error')}")
                    if i % 200 == 0 or i == len(todo):
                        rate = i / (time.perf_counter() - t0)
                        print(f"  {i}/{len(todo)}  {rate:.1f} articles/s  ETA {(len(todo) - i) / rate / 60:.1f} min  ({n_fail} failed)")
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted: dropping queued requests (those already in flight finish and are discarded) ...")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if interrupted:
            summarise(a.out, a.csv_out, a.scores)
            print("Re-run the same command to continue where it stopped.")
            raise SystemExit(130)
        if n_fail and n_ok == 0:
            raise SystemExit("Every request failed: is the server running and the SSH tunnel open?")

    summarise(a.out, a.csv_out, a.scores)


if __name__ == "__main__":
    main()
