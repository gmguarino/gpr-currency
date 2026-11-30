# How the sanction-risk index (R^US) is calculated

A plain-language explanation. The technical definition, options and commands are in the "R^US sanction-risk index" section of `README.md`; the keywords are listed in `docs/keywords.md`.

## The idea

People's Daily is the Chinese government's newspaper. When China feels threatened by sanctions, the paper writes about it more, and writes about it more seriously. We count and grade those articles, then combine them into one number per month (or week). We never ask anyone how worried China is: we measure what the paper says.

The index is built only from the text. No parameter of any currency model enters it, so it can later be used to test such a model.

## Step 1: find the articles that might matter

There are about 450,000 articles from 2010 to 2025. A language model cannot read them all in reasonable time, so we filter by keywords first. An article passes if it:

- mentions the US, the EU or "the West", **and**
- contains a sanctions word such as 制裁 (sanctions), 关税 (tariffs), 出口管制 (export controls), 冻结 (freeze) or SWIFT, anywhere in the article.

About 6,000 articles pass. This step only throws out clearly irrelevant articles; the next step corrects the mistakes. The full keyword list, with translations and where each one is defined in the code, is in `docs/keywords.md`.

## Step 2: let a language model read each one

For each surviving article, a language model (Qwen) fills in a short questionnaire:

- **Relevant?** Is it about US or allied measures against China, Chinese entities or the China camp (Russia, Iran...), or a lesson drawn from sanctions on a third country? Chinese counter-sanctions do not count.
- **Threat level, 0 to 3:**
  - 0: history, or nothing to do with China
  - 1: general complaints about sanctions
  - 2: a threat, a bill, an investigation
  - 3: new measures announced, in force or imminent
- **Type of measure:** asset freeze, blocking of banks, export controls or chip bans, investment bans, tariffs, or sanctions on individuals.
- **Scope:** a single firm, a sector, or the whole economy.

The model only describes what the text says. It never rates how harmful a measure is, because we do not want its opinion about harm to leak into the result, and articles about China's own responses (de-dollarisation, self-reliance) do not raise the score unless they describe an actual US measure.

## Step 3: turn the answers into numbers

There are two ingredients, as for weather risk: how likely, and how bad.

**How likely (P).** Each relevant article gets a threat score of 0, 1/3, 2/3 or 1 (the level divided by 3). Add them up for the month and divide by all articles published that month. This is the share of the paper's attention going to "China is being threatened"; call it F, for fear. We then squash it with

```
P = 1 - exp(-κ F)
```

which keeps P between 0 and 1, like a probability: more articles push it up, but it can never exceed 100%.

**How bad (I).** Each type of measure has a weight that we chose ourselves:

| Measure | Weight |
|---|---|
| Freezing a country's reserves, SWIFT cut-off | 1.0 |
| Blocking big banks (incl. secondary sanctions) | 0.8 |
| Export controls, Entity List, chip bans | 0.5 |
| Investment bans, delistings | 0.4 |
| Tariffs | 0.3 |
| Sanctions on individuals or small firms (and "other") | 0.1 |

The weight is multiplied by 0.5 for a single firm, 0.8 for a sector, or 1.0 for the whole economy. If an article lists several types, the largest weight is used. I is the average of these severities over the month's articles, counting the more threatening articles more heavily.

The weights are our judgement, but they live in the code (`scripts/sanction_risk_common.py`), not in the model's prompt, so they can be changed and the index recomputed without asking the model anything again.

## Step 4: multiply

```
R = P × I
```

This is "expected loss = chance × damage". A month with many threats about minor measures and a month with few threats about a reserve freeze can end up with similar scores; that is intended.

There is also a **financial version** (`R_fin`), which uses only the freeze and bank-blocking types. It is meant for comparison with an economic model's probability of a reserve freeze.

## Two extra knobs

- **Lessons from third countries (λ).** When the US freezes Russia's reserves, a Chinese article may say "this could happen to us". Those articles count, but with their threat multiplied by λ (default 0.5).
- **κ** controls how fast P climbs as articles pile up (default 1; to be calibrated later).

Both can be changed in the dashboard (`docs/sanction_risk_dashboard.html`) without rescoring.

## What to keep in mind

- It measures what the newspaper emphasises, which may differ from what officials really fear.
- The classifications are model estimates, so a sample is labelled by hand to measure how often the model is right (`scripts/sanction_risk_label_sample.py`).
- Articles that fail the keyword filter count as "not relevant", so the filter's recall matters; it can be checked with a recall sample (`--recall-sample`).
