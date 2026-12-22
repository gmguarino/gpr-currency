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

All coefficients come from fixed lookup tables that we chose ourselves. They live in the code (`scripts/sanction_risk_common.py`), not in the model's prompt, so they can be changed and the index recomputed without asking the model anything again. They are judgement calls and have not yet been calibrated.

There are two ingredients, as for weather risk: how likely (P), and how bad (I).

### Notation

| Symbol | Meaning | Comes from |
|---|---|---|
| a | one article that enters the index | |
| t | the period: a month, week or day | |
| D_t | number of **all** articles published in t | |
| threat_a | threat level, 0 to 3 | model |
| λ | global weight of third-country lessons (default 0.5) | our choice |
| m_a | lesson multiplier | lesson table |
| τ_a | weighted threat of the article | formula below |
| c_a | tone factor | tone table |
| w_a | weight of the measure type | type table |
| s_a | scope multiplier | scope table |
| v_a | severity of the article | w_a × s_a |
| κ | probability scale (default 1) | our choice |

"Enters the index" means relevant, and either aimed at China or the China camp, or a third-country lesson.

### Each article: three numbers

**1. Weighted threat τ.**

```
direct article:        τ_a = threat_a / 3
third-country lesson:  τ_a = (threat_a / 3) × λ × m_a
```

m_a depends on how the article ties the sanction to China and on how transferable the measure is:

| m: link to China \ transferability | none | possible | threatened |
|---|---|---|---|
| implicit | 0.2 | 0.4 | 0.7 |
| explicit | 0.4 | 0.7 | 1.0 |

**2. Tone factor c.**

| c: tone \ future reach | firm | sector | economy |
|---|---|---|---|
| dismissive | 0.5 | 0.6 | 0.7 |
| neutral | 0.8 | 1.0 | 1.2 |
| warning | 1.0 | 1.25 | 1.5 |
| alarmed | 1.2 | 1.6 | 2.0 |

**3. Severity v.**

```
v_a = w_a × s_a
```

where w_a is the **largest** weight among the article's measure types (0 if it names none) and s_a is the scope multiplier.

| Measure type | w |
|---|---|
| Freezing a country's reserves, SWIFT cut-off | 1.0 |
| Blocking big banks (incl. secondary sanctions) | 0.8 |
| Export controls, Entity List, chip bans | 0.5 |
| Investment bans, delistings | 0.4 |
| Tariffs | 0.3 |
| Sanctions on individuals or small firms, and "other" | 0.1 |

| Scope | s |
|---|---|
| a single firm | 0.5 |
| a sector | 0.8 |
| the whole economy | 1.0 |

### Each period: add up, then combine

All sums run over the articles a of period t that enter the index.

```
F_t   = Σ τ_a / D_t                 threat share, not weighted by tone (shown for reference)
Fc_t  = Σ (τ_a × c_a) / D_t         threat share, weighted by tone
P_t   = 1 - exp(-κ × Fc_t)          probability
I_t   = Σ (τ_a × v_a) / Σ τ_a       severity
R_t   = P_t × I_t                   the index
```

Written out in full, with every coefficient:

```
direct articles:  τ_a = threat_a / 3
lessons:          τ_a = threat_a / 3 × λ × m_a

R_t = [ 1 - exp( -κ × Σ(τ_a × c_a) / D_t ) ]  ×  [ Σ(τ_a × w_a × s_a) / Σ τ_a ]
      \__________________ P_t ______________/     \___________ I_t ___________/
```

Where each coefficient acts:

- **λ and m** are part of τ, so they change both P and I (they set how much a lesson article counts in the severity average).
- **c** appears only inside Fc, so it changes P and never I.
- **w and s** appear only in v, so they change I and never P.

(Why an exponential, what κ means and how it could be calibrated: [`sanction_risk_probability.md`](sanction_risk_probability.md).)

The exponential keeps P between 0 and 1: more articles push it up, but it never exceeds 1. If no article in the period carries a threat (Σ τ = 0), P = 0, I is undefined and the dashboard shows R = 0. The dashboard and this document quote **R × 1000**.

**Rolling averages** add up the sums Σ τ, Σ τ×c, Σ τ×v and D over the whole window and only then apply the formulas. They are not averages of the monthly R values.

## Step 4: the variants

**Financial index R_fin.** Only articles with a financial measure (freeze or bank blocking) are counted, and only those types set the weight:

```
Fc_fin = Σ (τ_a × c_a) / D_t                 over articles with a financial type
I_fin  = Σ (τ_a × w_fin,a × s_a) / Σ τ_a     w_fin = 1.0 (freeze) or 0.8 (bank blocking), the larger if both
R_fin  = [ 1 - exp(-κ × Fc_fin) ] × I_fin
```

It is meant for comparison with an economic model's probability of a reserve freeze.

**Tone factor off.** Set c_a = 1 for every article, so Fc_t = F_t. m is unchanged.

**Tariffs excluded.** Drop the articles whose only measure type is a tariff from all the sums. In articles that list a tariff and something else, take w_a over the other types. D_t does not change.

## A simpler alternative: the bin-score index S

The P × I index above needs several coefficients (κ, λ, the tone and lesson grids, the type weights and the scope multipliers) that are hard to calibrate. The **bin-score index S** is the default on the dashboard and follows the construction of Iacoviello and Tong's AI-GPR instead: a model grades each article on a 0 to 1 scale split into five bins, and the index is the aggregate of the grades, normalised by the number of articles. It reuses step 2 above (the features of every article are already extracted) and adds a second model call.

**Grading (`scripts/grade_sanction_risk.py`).** For each relevant article (about 930) the grader receives the extracted features, not the text: threat level, measure types, scope, tone, future reach, and for third-country lessons the link to China and the transferability. It places the article in one of five bins with the rubric in `GRADE_RUBRIC` (`scripts/sanction_risk_common.py`) and returns a score s_a in [0, 1], using the lower or upper part of the bin as the tone and the reach suggest:

| bin | score | what the features describe |
|---|---|---|
| 1 | 0.0 – 0.2 | retrospective mention, sanctions on others with no implication for China, no concrete measure |
| 2 | 0.2 – 0.4 | generic condemnation of sanctions in principle (threat 1); lesson with only an implicit link and no transferability; only low-weight measures on a single firm |
| 3 | 0.4 – 0.6 | explicit threat, bill or investigation against China (threat 2) of limited reach; a new low-weight measure (tariff, individual sanctions) taking effect; lesson saying a similar measure could be applied to China |
| 4 | 0.6 – 0.8 | new measure on a sector (export controls, investment bans) or a threatened financial measure; warning tone; lesson with a similar measure already threatened against China |
| 5 | 0.8 – 1.0 | new or imminent financial freeze, bank blocking or economy-wide measure; alarmed tone and economy-wide reach |

Articles that are not relevant score 0 and are never sent to the grader. The wording of the rubric is the only place where the weighting lives: there are no κ, λ, grids, type weights or scope multipliers. To change it, edit the rubric, bump `GRADE_PROMPT_VERSION` and rerun the grader (minutes; the extraction does not need redoing).

**Index.** With D_t = all articles of the period and s_a = 0 for articles that are not relevant or not graded:

```
S_t = (1 / S̄) × (1 / D_t) × Σ_{a=1..N_t} s_a
S̄   = mean over the base period (2010–2019) of  [ (1 / D_t) Σ s_a ]  computed on the DAILY series, divided by 100
```

This is equation (1) of Iacoviello and Tong (2026), with A_t renamed D_t (all articles published in the period, not just those matching the keywords) and N_t the articles that were scored; S̄ is the constant that gives the index a mean of 100 over the base period. In the code `S_scale = 1 / S̄` (`--base FROM TO`, default 2010 2019).
so the **daily** S averages 100 over 2010–2019 (the AI-GPR scales to a mean of 100 over 1985–2019; our data start in 2010). As in the paper, the constant is set on the daily index; the same constant is used for weeks and months, which therefore average a little under or over 100 (a mean of daily ratios is not the ratio for the month). Days on which no article was published are skipped when computing S̄. Rolling averages add the Σ s_a and the D over the window before dividing, as for R. `S_fin` counts only articles with a financial type (freeze or bank blocking); without tariffs, articles whose only type is a tariff score 0. Dividing by D_t accounts for changes in the newspaper's output over time and follows the original GPR index; the index is the intensity-weighted share of coverage devoted to sanction risk. Iacoviello and Tong also show that their index is robust to letting the scores enter on the extensive margin (count articles above a threshold) rather than the intensive margin (sum of scores); S is the intensive margin. The extensive-margin variant **S_ext** is also written (dashboard metric "High-score share"): an article counts 1 when its score is at least 0.6 (bins 4 and 5; `--high`), so with n_t = the number of such articles, `S_ext_t = (1 / S̄_ext) × n_t / D_t`, with S̄_ext set on the daily series in the same way as S̄. If S and S_ext move together, the index is driven by how many articles are high-risk and not by small differences within the bins; on our grades their monthly Spearman correlation is 0.81.

Commands: `grade_sanction_risk.py`, then `sanction_risk_aggregates.py --grades …`, then the dashboard (see the README).

## A worked example

A month with D = 1,000 articles, of which three enter the index, with λ = 0.5 and κ = 1.

| | Article | τ | c | v = w × s |
|---|---|---|---|---|
| A | New chip export controls on a sector (threat 3), presented as an alarming danger to the whole economy | 3/3 = 1 | alarmed, economy: 2.0 | 0.5 × 0.8 = 0.40 |
| B | New freeze of Russian reserves (threat 3): China is explicitly exposed, a similar measure is possible; warning tone, economy-wide reach | 3/3 × 0.5 × 0.7 = 0.35 | warning, economy: 1.5 | 1.0 × 1.0 = 1.00 |
| C | General complaint about US tariffs on a sector (threat 1), brushed off | 1/3 = 0.333 | dismissive, sector: 0.6 | 0.3 × 0.8 = 0.24 |

The sums:

```
Σ τ     = 1 + 0.35 + 0.333                        = 1.683
Σ τ × c = 1×2.0 + 0.35×1.5 + 0.333×0.6            = 2.725
Σ τ × v = 1×0.40 + 0.35×1.00 + 0.333×0.24         = 0.830
```

Then:

```
Fc = 2.725 / 1000                = 0.002725
P  = 1 - exp(-1 × 0.002725)      = 0.002721
I  = 0.830 / 1.683               = 0.493
R  = 0.002721 × 0.493            = 0.001342    ->  R × 1000 = 1.34
```

The same month under the variants:

| Variant | Fc | P | I | R × 1000 |
|---|---|---|---|---|
| As above | 0.002725 | 0.002721 | 0.493 | 1.34 |
| Tone factor off | 0.001683 | 0.001682 | 0.493 | 0.83 |
| Tariffs excluded (C dropped) | 0.002525 | 0.002522 | 0.556 | 1.40 |
| Financial index (B only) | 0.000525 | 0.000525 | 1.000 | 0.52 |

Excluding tariffs can raise R, as here: dropping a mild article lowers P a little but raises the average severity I more.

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
