# Why P is exponential, and what κ means

> κ belongs to the P × I index. The default dashboard metric, the bin-score index S, has no κ: see "A simpler alternative" in [`sanction_risk_method.md`](sanction_risk_method.md).

Background to the probability term of R^US (see [`sanction_risk_method.md`](sanction_risk_method.md)):

```
P = 1 - exp(-κ × Fc)
```

Fc is the tone-weighted share of articles conveying a threat. κ is not yet calibrated (default 1).

## The reading behind the formula

**Assumption:** new measures against China arrive at random, at an average of μ = κ × Fc per period.

What arrives is the **measure itself** (the sanction), not the articles. Fc is what we assume sets how often it arrives.

Cut the period into n tiny slices, each with a chance of about μ/n that a measure arrives. If the slices are independent, the chance that nothing arrives in any of them is

```
(1 - μ/n)^n   ->   exp(-μ)      as n grows
```

so the chance of **at least one** measure is

```
P = 1 - exp(-μ) = 1 - exp(-κ × Fc)
```

This is the Poisson (constant hazard) model.

## Why not simply P = μ

μ is an expected *number* of measures and can exceed 1. Two expected measures do not make a 200% chance, because several can fall in the same period.

| expected number μ | chance of at least one, P |
|---|---|
| 0.01 | 0.010 |
| 0.1 | 0.095 |
| 0.5 | 0.39 |
| 1 | 0.63 |
| 2 | 0.86 |

For small μ, P ≈ μ.

## What it assumes

- The rate is proportional to Fc: twice the weighted coverage means twice the rate.
- Fc = 0 means no measure can happen.
- Measures arrive independently. Real sanctions often come in waves, with one triggering the next.
- Nothing in the data shows that this shape is the right one; it is a modelling choice.

## The horizon

κ belongs to one horizon. Over h periods at the same rate, P = 1 - exp(-κ × Fc × h).

Fc is a share of articles, so it does not grow with the length of the period, and the same κ is currently used for the daily, weekly and monthly views. A given Fc therefore gives the same P for a day as for a month, which cannot both be right under this reading. A calibration must fix the horizon (for example "within the next month") and keep that meaning in every view.

## What the exponential does today

With κ = 1, Fc is so small that P is almost equal to Fc (figures for the `srus-v2` scores, tariffs included, tone factor on, rounded):

| View | highest Fc | how far P is below Fc there |
|---|---|---|
| Monthly | 0.020 | 1% |
| Daily | 0.16 | 8% |

So κ only rescales the numbers, R is practically Fc × I on the monthly view, and P should not be read as an actual probability of being sanctioned.

## Calibrating κ (to do)

1. Define the event, for example "at least one major new measure against China in the next h months".
2. List those measures independently of People's Daily, by a written rule and without looking at the index.
3. For each month t set y = 1 if an event falls in months t+1 to t+h, else 0. Only later months count, so that articles reporting an event do not count as predicting it.
4. Fit `P = 1 - exp(-(κ0 + κ × Fc))` by maximum likelihood. The baseline κ0 is needed because otherwise a month without articles predicts zero risk, and one event after it breaks the fit.
5. Check that the fit beats a constant probability (the plain event frequency). If it does not, κ only sets a scale.

**First trial (December 2026, not used anywhere).** Monthly, September 2018 to 2025, on the 22 events of `reference/sanctions_events.csv`, tariffs included:

| Horizon | months followed by an event | fitted κ0 | fitted κ |
|---|---|---|---|
| 1 month | 18% | 0.18 | 15 |
| 3 months | 44% | 0.51 | 43 |

Neither fit beat the constant probability by a significant margin, so these values are not a calibration. Possible reasons: the newspaper reacts to measures more than it anticipates them, or the event list is too short (it starts in 2018 and has unverified entries). The trial was a one-off computation; there is no script for it yet.

Another option is to fit κ to the probability of a currency model, but the index could then no longer serve as an independent test of that model.
