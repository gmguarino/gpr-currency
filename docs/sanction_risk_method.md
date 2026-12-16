# How the sanction-risk index (R^US) is calculated

A plain-language explanation. The technical definition, options and commands are in the "R^US sanction-risk index" section of `README.md`; the keywords are listed in `docs/keywords.md`.

## The idea

People's Daily is the Chinese government's newspaper. When China feels threatened by sanctions, the paper writes about it more, and writes about it more seriously. We count and grade those articles, then combine them into one number per month (or week, or day). We never ask anyone how worried China is: we measure what the paper says.

The index is built only from the text. No parameter of any currency model enters it, so it can later be used to test such a model.

## Step 1: find the articles that might matter

There are about 450,000 articles from 2010 to 2025. A language model cannot read them all in reasonable time, so we filter by keywords first. An article passes if it:

- mentions the US, the EU or "the West", **and**
- contains a sanctions word such as 制裁 (sanctions), 关税 (tariffs), 出口管制 (export controls), 冻结 (freeze) or SWIFT, anywhere in the article.

About 6,000 articles pass. This step only throws out clearly irrelevant articles; the next step corrects the mistakes. The full keyword list, with translations and where each one is defined in the code, is in `docs/keywords.md`.

## Step 2: let a language model read each one

For each surviving article, a language model (Qwen) fills in a short questionnaire. Every answer is a choice from a fixed list.

- **Relevant?** Is it about US or allied measures against China, Chinese entities or the China camp (Russia, Iran...), or a lesson drawn from sanctions on a third country? Chinese counter-sanctions do not count.
- **Threat level, 0 to 3:**
  - 0: history, or nothing to do with China
  - 1: general complaints about sanctions
  - 2: a threat, a bill, an investigation
  - 3: new measures announced, in force or imminent
- **Type of measure:** asset freeze, blocking of banks, export controls or chip bans, investment bans, tariffs, or sanctions on individuals.
- **Scope:** how wide the measure is as it stands: a single firm, a sector, or the whole economy.
- **Tone:** how the article words the risk to China: dismissive, neutral, warning or alarmed.
- **Future reach:** how widely the measure could spread across China if it escalates: firms, a sector, or the whole economy.
- **For third-country lessons only:**
  - **Link to China:** does the article merely invite the comparison (implicit), or say that China could be exposed (explicit)?
  - **Transferability:** could a similar measure hardly apply to China (none), could it apply (possible), or is it already being prepared or threatened (threatened)?

The model only describes what the text says. It never rates how harmful a measure is, and it never produces a coefficient, because we do not want its opinion about harm to leak into the result. Articles about China's own responses (de-dollarisation, self-reliance) do not raise the score unless they describe an actual US measure.

## Step 3: turn the answers into numbers

All the numbers below come from fixed lookup tables that we chose ourselves. They live in the code (`scripts/sanction_risk_common.py`), not in the model's prompt, so they can be changed and the index recomputed without asking the model anything again. They are judgement calls and have not yet been calibrated.

There are two ingredients, as for weather risk: how likely, and how bad.

### How likely (P)

**Threat score.** The threat level divided by 3: 0, 1/3, 2/3 or 1. For a third-country lesson it is also multiplied by λ and m (below). Call this τ.

**Tone factor c.** Each article's τ is weighted by its tone and future reach:

| Tone \ Future reach | firms | sector | economy |
|---|---|---|---|
| dismissive | 0.5 | 0.6 | 0.7 |
| neutral | 0.8 | 1.0 | 1.2 |
| warning | 1.0 | 1.25 | 1.5 |
| alarmed | 1.2 | 1.6 | 2.0 |

A neutral article about a sector counts as 1. An alarmed article about the whole economy counts double, a dismissive one about a few firms counts half.

**Lesson multiplier m.** When the US freezes Russia's reserves, a Chinese article may say "this could happen to us". Such articles count, but less than a direct threat: their τ is multiplied by λ (default 0.5) and by m:

| Link to China \ Transferability | none | possible | threatened |
|---|---|---|---|
| implicit | 0.2 | 0.4 | 0.7 |
| explicit | 0.4 | 0.7 | 1.0 |

**The formula.** Add up τ × c over the month and divide by all articles published that month:

```
Fc = sum(τ × c) / all articles
P  = 1 - exp(-κ × Fc)
```

Fc (for fear) is the share of the paper's attention going to "China is being threatened", weighted by tone. The exponential keeps P between 0 and 1, like a probability: more articles push it up, but it can never exceed 100%. κ controls how fast it climbs (default 1, to be calibrated later).

### How bad (I)

Each type of measure has a weight:

| Measure | Weight |
|---|---|
| Freezing a country's reserves, SWIFT cut-off | 1.0 |
| Blocking big banks (incl. secondary sanctions) | 0.8 |
| Export controls, Entity List, chip bans | 0.5 |
| Investment bans, delistings | 0.4 |
| Tariffs | 0.3 |
| Sanctions on individuals or small firms (and "other") | 0.1 |

The weight is multiplied by the scope: 0.5 for a single firm, 0.8 for a sector, 1.0 for the whole economy. If an article lists several types, the largest weight is used. I is the average of these severities over the month's articles, weighted by τ, so the more threatening articles count more. The tone factor c does not enter I.

## Step 4: multiply

```
R = P × I
```

This is "expected loss = chance × damage". A month with many threats about minor measures and a month with few threats about a reserve freeze can end up with similar scores; that is intended.

There is also a **financial version** (`R_fin`), which uses only the freeze and bank-blocking types. It is meant for comparison with an economic model's probability of a reserve freeze.

## A worked example

An article reports new chip export controls on a Chinese sector (threat level 3) and presents them as an alarming danger to the whole economy.

- τ = 3/3 = 1, and c = 2.0 (alarmed, economy), so it adds 2.0 to the sum behind P.
- Its severity is 0.5 (export controls) × 0.8 (sector) = 0.4, which enters the average I.

A second article reports a new freeze of Russian reserves (threat level 3) and says China is exposed and a similar measure is possible.

- τ = 1 × 0.5 (λ) × 0.7 (explicit, possible) = 0.35, multiplied by the article's own c in the sum behind P.

## Controls on the dashboard

The dashboard (`docs/sanction_risk_dashboard.html`) recomputes the index in the browser, without rescoring:

- **κ** and **λ**: the two scale parameters above.
- **Tone factor** (on by default): off sets c = 1 for every article. The lesson multiplier m stays.
- **Tariffs** (excluded by default): an article whose only measure is a tariff or anti-dumping duty is dropped, and in the others the tariff type no longer counts towards severity. Tariff articles are still read and scored.

## What to keep in mind

- It measures what the newspaper emphasises, which may differ from what officials really fear.
- The classifications are model estimates, so a sample is labelled by hand to measure how often the model is right (`scripts/sanction_risk_label_sample.py`).
- Tone and future reach are more open to interpretation than the other answers, so check their agreement with the hand labels before relying on the tone factor.
- Articles that fail the keyword filter count as "not relevant", so the filter's recall matters; it can be checked with a recall sample (`--recall-sample`).
- Articles scored with the earlier prompt version (`srus-v1`) have no tone or lesson answers; c and m are then 1.
