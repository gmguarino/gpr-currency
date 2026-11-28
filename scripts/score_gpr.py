"""Stage 2 of the GPR and sanction-risk indices: grade every candidate article 0-4 for geopolitical risk and 0-4 for sanction risk.

Reads data/processed/gpr_inputs.jsonl (the stage-1 candidates from gpr_candidates.py) and sends each excerpt to an
OpenAI-compatible chat server such as the vLLM server started by deploy/serve_vllm.sh, with many requests in
flight so that vLLM batches them. Both scales (0 none ... 4 severe) and the wording are in gpr_common.py; one call gives both scores.
Resumable: every result is appended to the output as soon as it arrives, so re-running continues where it stopped.

Writes data/processed/gpr_scores.jsonl (raw results) and gpr_scores.csv (article_id, date, gpr_score,
sanction_score, category, reason). Aggregate with scripts/gpr_aggregates.py.

Examples:
  uv run python scripts/score_gpr.py --limit 20            # smoke test on 20 articles
  uv run python scripts/score_gpr.py                       # all candidates, vLLM on localhost:8000
  uv run python scripts/score_gpr.py --no-reason           # score only: fewer output tokens
  uv run python scripts/score_gpr.py --wait 20             # wait up to 20 min for the server (tunnel/model still loading)
  uv run python scripts/score_gpr.py --summary-only        # just rebuild the CSV
  # recall check of the keyword filter (see gpr_candidates.py --recall-sample):
  uv run python scripts/score_gpr.py --inputs data/processed/gpr_recall_sample.jsonl \\
      --out data/processed/gpr_recall_scores.jsonl --csv-out data/processed/gpr_recall_scores.csv
  # against a local Ollama server instead of vLLM (Ollama needs reasoning_effort to switch thinking off):
  uv run python scripts/score_gpr.py --base-url http://localhost:11434/v1 --model qwen3.5:4b \\
      --extra-body '{"reasoning_effort": "none"}' --concurrency 2 --limit 10
"""

import argparse
import json
import os
import time
import http.client
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from gpr_common import PROMPT_VERSION, SCHEMA, SCHEMA_SCORE_ONLY, build_messages
from score_sentiment import check_prompt_version, chat_json, ensure_trailing_newline, read_jsonl


def wait_for_server(a: argparse.Namespace, minutes: float) -> None:
    """Block until the API answers (GET <base-url>/models), polling every 10 s; exit after ``minutes``."""
    url = a.base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {a.api_key}"})
    deadline, first = time.monotonic() + minutes * 60, True
    while True:
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    print(f"Server is up at {a.base_url}" if first else "Server is up, starting.")
                    return
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):  # reachable, but the key is wrong: waiting will not help
                raise SystemExit(f"Server at {a.base_url} refused the API key (HTTP {e.code}); set --api-key / VLLM_API_KEY.")
        except (urllib.error.URLError, http.client.HTTPException, OSError):  # incl. a tunnel accepting then closing
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"No answer from {url} after {minutes:g} min: is the model server running and the tunnel open?")
        if first:
            print(f"Waiting for the server at {a.base_url} (up to {minutes:g} min, Ctrl-C to stop) ...")
            first = False
        time.sleep(10)


def score_one(art: dict, a: argparse.Namespace) -> dict:
    schema = SCHEMA if a.reason else SCHEMA_SCORE_ONLY
    fail = {"id": art["id"], "date": art["date"], "score": None, "sanction_score": None, "category": "", "reason": "", "model": a.model,
            "prompt": PROMPT_VERSION}
    parsed, resp, err = chat_json(a, build_messages(art["title"], art["excerpt"], a.reason), schema, a.max_tokens, "gpr")
    if parsed is None:
        return {**fail, "error": err}
    try:
        score = int(parsed["score"])
        sanction = int(parsed["sanction_score"])
        if not (0 <= score <= 4 and 0 <= sanction <= 4):
            raise ValueError(f"score out of range: {score}, {sanction}")
    except (KeyError, TypeError, ValueError) as e:
        return {**fail, "error": f"{type(e).__name__}: {e}"}
    usage = resp.get("usage", {})
    return {"id": art["id"], "date": art["date"], "score": score, "sanction_score": sanction, "category": str(parsed.get("category", "")),
            "reason": str(parsed.get("reason", "")), "model": a.model, "prompt": PROMPT_VERSION,
            "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens")}


def summarise(scores_path: Path, csv_out: Path) -> None:
    rows = read_jsonl(scores_path)
    if not rows:
        print("No scores yet.")
        return
    df = pd.DataFrame(rows).drop_duplicates("id", keep="last")  # latest attempt per article wins
    done = df[df["score"].notna()].copy()
    done["score"] = done["score"].astype(int)
    done["sanction_score"] = done["sanction_score"].astype(int)
    done = done.sort_values("id")
    done[["id", "date", "score", "sanction_score", "category", "reason"]].rename(
        columns={"id": "article_id", "score": "gpr_score"}).to_csv(csv_out, index=False)
    dist = done["score"].value_counts().reindex(range(5), fill_value=0)
    sdist = done["sanction_score"].value_counts().reindex(range(5), fill_value=0)
    print(f"Summary: {len(done)} scored, {len(df) - len(done)} failed (re-run to retry). "
          f"GPR mean {done['score'].mean():.2f}, per level 0-4: {dist.tolist()}; "
          f"sanction mean {done['sanction_score'].mean():.2f}, per level: {sdist.tolist()}. Wrote {csv_out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="qwen", help="model name the server expects (vLLM: SERVED_MODEL_NAME)")
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY")
    p.add_argument("--concurrency", type=int, default=64, help="requests in flight (vLLM batches them)")
    p.add_argument("--limit", type=int, help="score only the first N unscored articles (smoke test)")
    p.add_argument("--no-reason", dest="reason", action="store_false", help="ask for the score only")
    p.add_argument("--max-tokens", type=int, default=None, help="default 130, or 30 with --no-reason")
    p.add_argument("--wait", type=float, nargs="?", const=30, default=None, metavar="MINUTES",
                   help="wait up to MINUTES (default 30 if given without a value) for the API to answer before scoring, "
                        "e.g. while the model server is still loading or the SSH tunnel is not up yet")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--extra-body", type=json.loads, default={}, help="JSON merged into each request body")
    p.add_argument("--inputs", type=Path, default=Path("data/processed/gpr_inputs.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/processed/gpr_scores.jsonl"))
    p.add_argument("--csv-out", type=Path, default=Path("data/processed/gpr_scores.csv"))
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 130 if a.reason else 30

    if a.summary_only:
        summarise(a.out, a.csv_out)
        return

    if not a.inputs.exists():
        raise SystemExit(f"{a.inputs} not found: run scripts/gpr_candidates.py first.")
    articles = read_jsonl(a.inputs)
    existing = read_jsonl(a.out)
    check_prompt_version(existing, a.out, PROMPT_VERSION)
    done = {r["id"] for r in existing if r.get("score") is not None}
    todo = [x for x in articles if x["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(articles)} candidate articles, {len(done)} already scored, {len(todo)} to do "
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
        futures = [pool.submit(score_one, art, a) for art in todo]
        try:
            with a.out.open("a", encoding="utf-8") as f:
                for i, fut in enumerate(as_completed(futures), 1):
                    res = fut.result()
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()  # every result is on disk straight away, so nothing is lost if we are killed
                    n_ok += res["score"] is not None
                    n_fail += res["score"] is None
                    if res["score"] is None and n_fail <= 3:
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
            summarise(a.out, a.csv_out)
            print("Re-run the same command to continue where it stopped.")
            raise SystemExit(130)
        if n_fail and n_ok == 0:
            raise SystemExit("Every request failed: is the server running? (deploy/serve_vllm.sh status)")

    summarise(a.out, a.csv_out)


if __name__ == "__main__":
    main()
