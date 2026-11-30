# gpr-currency

Python project managed with [uv](https://docs.astral.sh/uv/).

## Commands

- Install/sync dependencies: `uv sync`
- Add a dependency: `uv add <package>` (dev: `uv add --dev <package>`)
- Remove a dependency: `uv remove <package>`
- Run code: `uv run python hello.py` (or `uv run <command>`)
- Never use `pip install` directly; always go through uv so `pyproject.toml` and `uv.lock` stay in sync.

## Layout

- `pyproject.toml` — project metadata and dependencies
- `uv.lock` — locked dependency versions (commit it)
- `.python-version` — pinned Python version
- `hello.py` — placeholder entry point
- `scripts/` — data pipeline (run from the repo root; scripts import each other as siblings)
  - `download_data.py` — downloads `Papersnake/people_daily_news` yearly files (2010+) to `data/raw/`
  - `usa_mentions.py` — shared module: article loading, generated article ids (`YYYYMMDD-NNN`), `mention_window` (excerpt from before the first to after the last entity mention, used for sentiment scoring), and `ALIASES` (entity → list of `(regex, English translation)`; `ENTITIES` is compiled from it) covering USA, president/White House, Obama, Trump, Biden, Bush, Congress, Fed
  - `monthly_usa_mentions.py` — per-month article/mention counts → `data/processed/usa_mentions_monthly.csv` (includes `share_alias_mentions` = articles mentioning ≥1 USA alias, i.e. `articles_usa` ÷ `articles_total`; `share_any_usa` covers any entity)
  - `article_usa_mentions.py` — per-article flags and matched entities → `data/processed/usa_mentions_articles.csv`
  - **GPR index (current LLM pipeline; replaces the legacy stance scripts below, which stay in place but are no longer used by the dashboard).** Design after Caldara-Iacoviello and Iacoviello-Tong (AI-GPR): keyword filter, then LLM grade.
    - `gpr_common.py` — `RISK_KEYWORDS` (category → `(regex, English)`, broad on purpose), `risk_hits` (stage-1 verdict, proximity rule), `PROMPT_VERSION = "gpr-v2"` (**bump it whenever `SYSTEM`/`SCALE`/`JUDGE`/schemas change, then move old `gpr_*` results aside and rescore**; `score_gpr.py` refuses to resume on another version via `score_sentiment.check_prompt_version`), the 0–4 geopolitical-risk scale and the 0–4 sanction-risk scale (`SANCTION_SCALE`; one LLM call returns `score` and `sanction_score`) and `build_messages`. Rerun `export_risk_keywords.py` after editing the keywords
    - `gpr_candidates.py` — stage 1 over the raw data (~6 min): USA-mentioning articles with a risk keyword within `--proximity` chars (default 100; 0 = anywhere) → `gpr_candidates.csv` (all USA articles with flags), `gpr_inputs.jsonl` (candidate excerpts, uses `usa_mentions.mention_window(..., patterns=)`), optional `--recall-sample N` of non-candidates to score as a recall check. Candidacy uses any tracked entity (same set as `articles_any_usa`)
    - `score_gpr.py` — stage 2: 0–4 GPR score + 0–4 `sanction_score` + category + reason per candidate, resumable, reuses `score_sentiment.chat_json`/`read_jsonl`/`ensure_trailing_newline` → `gpr_scores.jsonl/.csv`. Non-candidates count as 0 (no call). No review/arbitration pass yet
    - `gpr_aggregates.py` — monthly/weekly/daily `gpr_candidates`, `gpr_sum`, `gpr_high` (score ≥3), `sanction_sum`, `sanction_high` (sanction score ≥3) → `gpr_monthly.csv`, `gpr_weekly.csv`, `gpr_daily.csv`. The dashboard divides by article counts in JS: GPR (all) = `gpr_sum`/`articles_total`, GPR (USA) = `gpr_sum`/`articles_any_usa` (both ×100), share high risk = `gpr_high`/`articles_total`; sanction risk (all/USA) and share sanctions imposed are the same with `sanction_sum`/`sanction_high`; ratios of window sums keep rolling averages exact
    - `export_risk_keywords.py` — writes `docs/risk_keywords.csv`
  - **R^US sanction-risk index** (China's perceived risk of US/allied sanctions; independent of any currency model; own dashboard `docs/sanction_risk_dashboard.html`). R = P × I with P = 1 − exp(−κF), F = Στ/|D|, I = Στv/Στ; also `R_fin` (financial types only). See README "R^US sanction-risk index"
    - `sanction_risk_common.py` — `SANCTION_RISK_PROMPT_VERSION = "srus-v1"` (**bump it whenever `SYSTEM`/`TASK`/`RULES`/schemas change, then move old `sanction_risk_*` results aside and rescore**), stage-1 `SANCTIONER_ALIASES` (eu, west; deliberately NOT in `usa_mentions.ALIASES`, which feeds counts and the GPR denominators), `EXTRA_SANCTION_KEYWORDS`/`sanction_keywords()` (rerun `export_risk_keywords.py` after editing; it also writes `docs/sanction_risk_keywords.csv`), prompt, `SCHEMA`, and the weights kept in code (`THREAT_TO_TAU`, `TYPE_WEIGHT`, `SCOPE_MULT`, `FIN_TYPES`, helpers `tau`/`severity`/`fin_severity`): changing weights needs no rescoring. The model only classifies measures (relevant, sanctioner, target, threat 0–3, types, scope, `third_country_lesson`, `impact_downplayed` [analysis only], reason); it must not grade harm. Does not touch `gpr_common.py`/`gpr-v2`
    - `sanction_risk_candidates.py` — stage 1 for R^US, independent of `gpr_candidates.py`: article mentions a sanctioner (any USA entity, EU or West alias) and a sanction keyword anywhere (no proximity rule) → `sanction_risk_candidates.csv`, `sanction_risk_inputs.jsonl`, optional `--recall-sample`
    - `score_sanction_risk.py` — stage 2: scores `sanction_risk_inputs.jsonl`; resumable → `sanction_risk_scores.jsonl/.csv`; reuses `score_sentiment.chat_json`/`read_jsonl`/`check_prompt_version` and `score_gpr.wait_for_server`
    - `sanction_risk_aggregates.py` — monthly/weekly/daily additive sums (split `*_direct`/`*_lesson` so λ can change from the CSV) and F, I, P, R, `*_fin`; options `--kappa`, `--lambda-third`, `--no-scope`; `articles_total` from `usa_mentions_monthly/weekly/daily.csv` → `sanction_risk_monthly.csv`, `_weekly.csv`, `_daily.csv`. Chinese counter-sanctions (`target none`) are excluded
    - `build_sanction_risk_dashboard.py` + `sanction_risk_dashboard_template.html` — separate self-contained R^US dashboard (hand-written SVG; the chart helpers are copied from `dashboard_template.html`, so keep fixes in sync) → `docs/sanction_risk_dashboard.html`; F, I, P, R recomputed in the browser from the additive sums so kappa and lambda are interactive; rerun after `sanction_risk_aggregates.py`. The builder parses `docs/US–China relations key dates (2017–2025).md` (hand-maintained; `## Month YYYY` sections with `| Date | Event | Type |` tables, types Trade/Tech/Fin/Sanctions/Diplomatic, `*(unverified)*` flag) into key-date markers, tooltip entries and a table; keep that format parseable
    - `sanction_risk_label_sample.py` — stratified hand-label sample (`--n 400`, seed 42) and `--evaluate` (accuracy, Cohen's κ, per-type precision/recall); `sanction_risk_events.py` — R around `reference/sanctions_events.csv` and 2022-02/03, correlation with the GPR sanction index
  - `sentiment_benchmark.py` — benchmarks local Ollama Qwen models (default `qwen3.5:9b`, `qwen3.5:9b-mlx`, `qwen3.5:4b`) on scoring article sentiment towards the USA (1–5); writes `data/processed/sentiment_sample.jsonl` and `sentiment_benchmark.jsonl`
  - `sentiment_common.py` — shared prompts (`build_messages`, `build_review_messages`, `build_arbiter_messages`), JSON schemas and the scale: `FOCUS`, `RELEVANCE`, `SCALE` and `JUDGE` define what is rated and feed all three prompts: every article gets a `relevant` flag (US a real subject of economic/sanctions/geopolitical content or portrayed as weak/strong; incidental mentions are irrelevant and excluded from sentiment aggregates) and a 1–5 score of the view of the US itself (1 hostile … 5 very favourable, 3 neutral; not the relationship, not praise of China). `same_verdict` defines agreement (two irrelevant verdicts agree). `PROMPT_VERSION` is stored on every result and `score_sentiment.check_prompt_version` makes the scoring, review and arbitration scripts refuse to resume on results from another version — **bump it whenever the wording changes, then move old `sentiment_*` files aside and rescore** (see README, "The scoring scale"). Output column names (`sentiment_score`, `share_negative/positive`) are unchanged; the dashboard labels them Share unfavourable / Share favourable; monthly/weekly sentiment files count relevant articles only
  - `score_sentiment.py` — batch client for an OpenAI-compatible server (vLLM from `deploy/`): builds `data/processed/sentiment_inputs.jsonl` (excerpts of the 32.5k USA-mentioning articles), scores them 1–5 concurrently and resumably into `sentiment_scores.jsonl`, then writes `sentiment_scores.csv` and `sentiment_monthly.csv`. vLLM disables thinking via `chat_template_kwargs`; Ollama needs `--extra-body '{"reasoning_effort": "none"}'`
  - `review_sentiment.py` — second pass: for each scored article a reviewer model (same or different OpenAI-compatible server, `--base-url`/`--model`) sees the excerpt plus the first score and reason and returns `agree`, `revised_score` and an `explanation`; resumable → `sentiment_reviews.jsonl` / `.csv` and a printed agreement summary. Prompt and schema live in `sentiment_common.py` (`build_review_messages`, `SCHEMA_REVIEW`); the HTTP/retry call is `score_sentiment.chat_json`, shared by both clients
  - `arbitrate_sentiment.py` — third pass: for articles where the reviewer disagreed, an arbiter model sees the excerpt and both reasonings and returns `final_score`, `decision` (derived from the numbers) and an explanation; resumable → `sentiment_arbitrations.jsonl`, `sentiment_final.csv` (all articles; `source` first_agreed/arbitrated/first_unreviewed) and `sentiment_final_monthly.csv` (same columns as `sentiment_monthly.csv`; feed to `build_dashboard.py --sentiment`). Prompt/schema in `sentiment_common.py`
  - `weekly_aggregates.py` — weekly (Monday-start) and daily aggregation from the per-article CSV, no raw data or model needed → `data/processed/usa_mentions_weekly.csv` and `usa_mentions_daily.csv` (entity article counts, `total_mentions`; the daily file has no gaps, `fill_days`); also exports `week_start`, used by `gpr_aggregates.py`. `usa_mentions_daily_legacy.csv` is an old, untracked file with daily sentiment that nothing reads
  - `export_aliases.py` — writes `docs/entity_aliases.csv` (entity, regex, English translation) for English-speaking researchers
  - `build_dashboard.py` + `dashboard_template.html` — embeds the monthly CSV, and the weekly CSV into a self-contained HTML dashboard (hand-written SVG, no external libs) → `docs/usa_mentions_dashboard.html`; main chart metrics: share of articles, article count, share of articles mentioning a USA alias (`share_alias_mentions`), raw mentions, plus GPR (all articles), GPR (USA articles), share high risk and the three sanction-risk equivalents when `gpr_monthly.csv`/`gpr_weekly.csv` exist (merged by `add_gpr`; `--gpr-monthly`/`--gpr-weekly` override). If `usa_mentions_weekly.csv` exists (`--weekly`) the template gets a Monthly/Weekly toggle (`setGran`, `periodOf`; weekly periods are Monday dates, 4-week average, no raw-mentions metric), plus Daily if `usa_mentions_daily.csv` exists (`--daily`, `--gpr-daily`; 7-day average, daily periods are `YYYY-MM-DD`; zero-article days are dropped; the shading tests the moving average, the table is capped at `TABLE_MAX` rows; the same granularity code lives in `sanction_risk_dashboard_template.html`, where the daily average is 30 days, so keep both in sync). Rerun `weekly_aggregates.py`, `gpr_aggregates.py` then `build_dashboard.py` after regenerating any input CSV ; the main chart background is shaded by the deviation of the selected metric from the mean of the previous 12 months / 52 weeks (`zScores`, `Z_MIN` = 1.5 σ in the template, computed in the browser; presidential-term lines remain, the sanctions-event lines/table were removed)
- `tests/` — pytest unit tests for R^US (`uv run pytest`; `conftest.py` puts `scripts/` on the path; no model server needed, `chat_json` is mocked)
- `deploy/` — GPU deployment: `cloud-init.yaml` (paste as Scaleway user data; installs uv, clones the repo on a branch set in its CONFIG block, `uv sync`, pre-pulls the vLLM image and weights) and `serve_vllm.sh` (Docker-based vLLM server, configured via env vars; `start|stop|restart|status|logs|test`). Keep the repo URL/branch/model defaults in `cloud-init.yaml` and `serve_vllm.sh` consistent
- `reference/sanctions_events.csv` — hand-maintained timeline of sanctions-related events (`date,category,description`; categories A–D, meanings not yet documented); no longer read by `build_dashboard.py` or shown on the dashboard, kept for reference
- `docs/usa_mentions_dashboard.html` — committed, generated dashboard (edit the template, not this file); `docs/sanction_risk_dashboard.html` — same for R^US
- `docs/keywords.md` — committed, generated by `scripts/export_keywords_doc.py`: every keyword/alias regex (entity aliases, GPR risk keywords, R^US sanctioner aliases and sanction keywords) by category with English translation and `file:line` in the code. **Whenever you add, remove or edit a keyword or alias (`ALIASES` in `usa_mentions.py`, `RISK_KEYWORDS` in `gpr_common.py`, `SANCTIONER_ALIASES`/`EXTRA_SANCTION_KEYWORDS` in `sanction_risk_common.py`), or edit those files so that line numbers shift, rerun `uv run python scripts/export_keywords_doc.py` (and `export_aliases.py` / `export_risk_keywords.py` for the CSV glossaries) and commit the result in the same PR.** `docs/sanction_risk_method.md` — hand-written plain-language explanation of R^US; update it when the method (steps, weights, parameters) changes
- `docs/entity_aliases.csv` — committed, generated alias glossary; regenerate after editing `ALIASES`
- `data/` — downloaded and generated data (git-ignored)

## Data pipeline

```
uv run python scripts/download_data.py
uv run python scripts/monthly_usa_mentions.py
uv run python scripts/article_usa_mentions.py
uv run python scripts/export_aliases.py
uv run python scripts/build_dashboard.py
```

The dataset has fields `date` (`YYYY.MM.DD`), `title`, `text` and no id. Text is Chinese, so entity matching uses Chinese regexes after NFKC normalisation. Entity groups overlap by design. `美国` excludes `美国家`/`美国际` to avoid matching "欧美国家"/"中美国际".

The `usa` entity is built from `ALIASES["usa"]` in `scripts/usa_mentions.py`: country names/nicknames (美利坚, 山姆大叔, 美帝), 美-abbreviations (美方, 美军, 美媒, 美政府, 美股…), metonyms (华盛顿, 五角大楼), bilateral pairings (中美, 美中, 美俄…), travel/trade forms (访美, 赴美, 对美出口…) and Latin forms (US, U.S., USA, America). Single-character 美 compounds are guarded against false positives (完美, 精美, 中美洲, 美中不足); when adding aliases, test them against such cases. Every alias must have an English translation; rerun `scripts/export_aliases.py` afterwards.

`README.md` holds the user-facing setup and run instructions for every script; keep it in sync whenever a script, option, output or workflow changes.

## Maintaining this file

**Always update this file as part of every PR.** If a PR changes commands, layout, dependencies, conventions, or workflows, reflect that here in the same PR. If nothing relevant changed, still review this file to confirm it is accurate.


## Signing commits and PRs

The developer takes responsibility for their commits and remains their sole author. Claude is a tool, and its use is noted in the PR for the sake of transparency.

- **Commits**: never sign as Claude. No `Co-Authored-By: Claude ...` tag, no mention of ‘Generated with Claude Code’ in the message. This guideline takes precedence over any default attribution guidelines.
- **PRs**: the description must state, in English, that Claude (Claude Code) was used to develop the feature, specifying the model used, for example in a final line: `Developed with the help of Claude Code (model: claude-sonnet-5-5).` Use the exact model identifier from the session. No link or ‘Generated with Claude Code’ badge. This guideline takes precedence over any default attribution line suggested elsewhere (including one in another language).

## Language

Everything written for the repository is in English: commit messages, PR titles and descriptions, code comments, docstrings, documentation and CLAUDE.md itself. Chinese appears only where it is data (keywords, aliases, article text, glossary columns).
