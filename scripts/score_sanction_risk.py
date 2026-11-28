"""Stage 2 of R^US: classify the sanction measures against China that each candidate article describes.

Takes the stage-1 candidates (data/processed/gpr_inputs.jsonl from gpr_candidates.py) whose risk categories include
sanctions_trade or financial (see gpr_candidates.csv) and sends each excerpt to an OpenAI-compatible chat server such
as the vLLM server started by deploy/serve_vllm.sh (reached through the SSH tunnel on localhost:8000). The model only
classifies the measures (relevance, sanctioner, target, threat 0-3, types, scope, flags); the weights that turn this into
an index are in sanction_risk_common.py, so they can change without rescoring.
Resumable: every result is appended as soon as it arrives, so re-running continues where it stopped.

Writes data/processed/sanction_risk_scores.jsonl (raw) and sanction_risk_scores.csv. Aggregate with
scripts/sanction_risk_aggregates.py.

Examples:
  uv run python scripts/score_sanction_risk.py --limit 20 --wait   # smoke test, waits for the tunnel/server
  uv run python scripts/score_sanction_risk.py --wait              # all selected candidates
  uv run python scripts/score_sanction_risk.py --summary-only      # just rebuild the CSV
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from sanction_risk_common import (SANCTION_RISK_PROMPT_VERSION as PROMPT_VERSION, SANCTIONERS, SCHEMA, SCHEMA_SCORE_ONLY, SCOPES,
                                  TARGETS, TYPES, build_messages)
from score_gpr import wait_for_server
from score_sentiment import check_prompt_version, chat_json, ensure_trailing_newline, read_jsonl

PROC = Path("data/processed")


def select_articles(articles: list[dict], candidates: Path, categories: list[str]) -> list[dict]:
    """Keep the articles whose stage-1 risk categories include any of ``categories``."""
    if not candidates.exists():
        raise SystemExit(f"{candidates} not found: run scripts/gpr_candidates.py first.")
    c = pd.read_csv(candidates, usecols=["article_id", "risk_categories"], dtype=str).fillna("")
    want = set(categories)
    keep = {r.article_id for r in c.itertuples() if want & set(r.risk_categories.split(";"))}
    return [x for x in articles if x["id"] in keep]


def _bool(v) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"not a boolean: {v!r}")
    return v


def _enum(v, allowed: list[str], name: str) -> str:
    if v not in allowed:
        raise ValueError(f"{name} not in {allowed}: {v!r}")
    return v


def parse_result(parsed: dict) -> dict:
    """Validate the model's JSON; raise (KeyError/TypeError/ValueError) when malformed."""
    threat = parsed["threat"]
    if isinstance(threat, bool) or int(threat) != threat or not 0 <= int(threat) <= 3:
        raise ValueError(f"threat out of range: {threat!r}")
    types = parsed["types"]
    if not isinstance(types, list):
        raise ValueError(f"types is not a list: {types!r}")
    return {
        "relevant": _bool(parsed["relevant"]), "sanctioner": _enum(parsed["sanctioner"], SANCTIONERS, "sanctioner"),
        "target": _enum(parsed["target"], TARGETS, "target"), "threat": int(threat),
        "types": sorted({_enum(t, TYPES, "type") for t in types}), "scope": _enum(parsed["scope"], SCOPES, "scope"),
        "third_country_lesson": _bool(parsed["third_country_lesson"]), "impact_downplayed": _bool(parsed["impact_downplayed"]),
    }


def score_one(art: dict, a: argparse.Namespace) -> dict:
    schema = SCHEMA if a.reason else SCHEMA_SCORE_ONLY
    fail = {"id": art["id"], "date": art["date"], "relevant": None, "model": a.model, "prompt": PROMPT_VERSION}
    parsed, resp, err = chat_json(a, build_messages(art["title"], art["excerpt"], a.reason), schema, a.max_tokens, "srus")
    if parsed is None:
        return {**fail, "error": err}
    try:
        res = parse_result(parsed)
    except (KeyError, TypeError, ValueError) as e:
        return {**fail, "error": f"{type(e).__name__}: {e}"}
    usage = resp.get("usage", {})
    return {"id": art["id"], "date": art["date"], **res, "reason": str(parsed.get("reason", "")), "model": a.model,
            "prompt": PROMPT_VERSION, "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens")}


def summarise(scores_path: Path, csv_out: Path) -> None:
    rows = read_jsonl(scores_path)
    if not rows:
        print("No scores yet.")
        return
    df = pd.DataFrame(rows).drop_duplicates("id", keep="last")  # latest attempt per article wins
    done = df[df["relevant"].notna()].copy().sort_values("id")
    out = done.rename(columns={"id": "article_id"})
    out["types"] = out["types"].apply(lambda t: ";".join(t) if isinstance(t, list) else "")
    cols = ["article_id", "date", "relevant", "sanctioner", "target", "threat", "types", "scope", "third_country_lesson",
            "impact_downplayed", "reason"]
    out[cols].to_csv(csv_out, index=False)
    rel = done[done["relevant"] == True]  # noqa: E712
    print(f"Summary: {len(done)} scored, {len(df) - len(done)} failed (re-run to retry); {len(rel)} relevant "
          f"({int((rel['third_country_lesson'] == True).sum())} third-country lessons). Wrote {csv_out}")  # noqa: E712
    if len(rel):
        print("  per threat level 0-3:", rel["threat"].value_counts().reindex(range(4), fill_value=0).tolist(),
              "| targets:", rel["target"].value_counts().to_dict())
        print("  types:", pd.Series([t for ts in rel["types"] for t in ts]).value_counts().to_dict())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="qwen", help="model name the server expects (vLLM: SERVED_MODEL_NAME)")
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY")
    p.add_argument("--concurrency", type=int, default=64, help="requests in flight (vLLM batches them)")
    p.add_argument("--limit", type=int, help="score only the first N unscored articles (smoke test)")
    p.add_argument("--no-reason", dest="reason", action="store_false", help="do not ask for the reason")
    p.add_argument("--max-tokens", type=int, default=None, help="default 200, or 120 with --no-reason")
    p.add_argument("--wait", type=float, nargs="?", const=30, default=None, metavar="MINUTES",
                   help="wait up to MINUTES (default 30 if given without a value) for the API to answer before scoring")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--extra-body", type=json.loads, default={}, help="JSON merged into each request body")
    p.add_argument("--inputs", type=Path, default=PROC / "gpr_inputs.jsonl")
    p.add_argument("--candidates", type=Path, default=PROC / "gpr_candidates.csv")
    p.add_argument("--categories", default="sanctions_trade,financial",
                   help="comma-separated stage-1 risk categories; articles with any of them are scored")
    p.add_argument("--out", type=Path, default=PROC / "sanction_risk_scores.jsonl")
    p.add_argument("--csv-out", type=Path, default=PROC / "sanction_risk_scores.csv")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 200 if a.reason else 120

    if a.summary_only:
        summarise(a.out, a.csv_out)
        return

    if not a.inputs.exists():
        raise SystemExit(f"{a.inputs} not found: run scripts/gpr_candidates.py first.")
    articles = select_articles(read_jsonl(a.inputs), a.candidates, [c.strip() for c in a.categories.split(",") if c.strip()])
    existing = read_jsonl(a.out)
    check_prompt_version(existing, a.out, PROMPT_VERSION)
    done = {r["id"] for r in existing if r.get("relevant") is not None}
    todo = [x for x in articles if x["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(articles)} articles in categories {a.categories}, {len(done)} already scored, {len(todo)} to do "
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
                    f.flush()  # every result is on disk straight away
                    ok = res["relevant"] is not None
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
            summarise(a.out, a.csv_out)
            print("Re-run the same command to continue where it stopped.")
            raise SystemExit(130)
        if n_fail and n_ok == 0:
            raise SystemExit("Every request failed: is the server running and the SSH tunnel open?")

    summarise(a.out, a.csv_out)


if __name__ == "__main__":
    main()
