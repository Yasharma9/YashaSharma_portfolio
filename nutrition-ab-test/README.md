# Nutrient recipe A/B test: K/N and K/Ca ratios

A randomized trial of nutrient recipes in tomato polyhouses, analysed the way a product A/B test is: one pre-registered primary metric, guardrails, multiple-comparison control and a money decision.

**Live dashboard:** [nutrition-ab-test.html](https://yasharma9.github.io/YashaSharma_portfolio/nutrition-ab-test.html)

All data here is **sample data** made by `make_trial_data.py` with a fixed seed. It does not come from any farm or company. Values are set to typical Indian polyhouse tomato levels:

- **Yield:** about 0.5 kg/m² per week, about 15 kg/m² over a 30-week harvest
- **Fertiliser:** about Rs 1.2/m² per week
- **Price:** Rs 20/kg farm-gate
- **Recipe effects:** modest, in line with potassium trials

## The trial

| Recipe | K/N | K/Ca | Role |
|---|---|---|---|
| A | 1.6 | 1.2 | current recipe, control |
| B | 2.0 | 1.2 | more potassium relative to nitrogen |
| C | 1.6 | 1.6 | more potassium relative to calcium |
| D | 2.0 | 1.6 | both |

- **Design:** 2 × 2 factorial in a randomized complete block design. 4 polyhouses × 8 domes, with 2 domes of each recipe per polyhouse.
- **Timeline:**
  - weeks 1–6: baseline, every dome on recipe A
  - weeks 7–9: adjustment
  - weeks 10–16: analysis window
- **Metrics:**
  - **primary:** marketable yield (kg/m² per week)
  - **secondary:** total yield, fruit weight, Brix, stem growth
  - **guardrails:** blossom-end rot (+1.0 point margin) and marketable share (−1.5 point margin)

## Results (sample data)

| Recipe vs A | Plain t-test | CUPED / ANCOVA | Holm p | Blossom-end rot | Net Rs/m² per week |
|---|---|---|---|---|---|
| B | +4.1%, p 0.24 | **+5.8% [+2.1, +9.4]**, p 0.004 | **0.011** | pass (+0.2 pts) | **+0.44** (P(profit) 99%) |
| C | +2.0%, p 0.60 | +3.1%, p 0.10 | 0.19 | fail (+1.9 pts) | +0.22 |
| D | −2.9%, p 0.46 | +0.6%, p 0.74 | 0.74 | fail (+2.8 pts) | −0.14 |

- **Recommendation:** recipe B. It's significant after Holm correction, passes both guardrails, and pays back its extra fertiliser (about Rs 54,000 per acre per season). It also raises Brix by about +0.27 °Bx.
- **CUPED makes the difference.** It removed 72% of the variance (ρ = 0.82 within recipe and polyhouse), the same as running the trial with 3.5× as many domes. The plain t-test misses recipe B's gain (p 0.24).
- **Factorial ANOVA:** neither ratio's main effect is significant on its own (K/N p 0.20, K/Ca p 0.44), but the **K/N × K/Ca interaction is** (p 0.003). Raising K/N pays only while K/Ca stays low, because high K/Ca brings blossom-end rot.
- **Checks:**
  - randomization balance: p 0.66
  - Shapiro-Wilk: p 0.16
  - Levene: p 0.71
  - recipe × polyhouse interaction: p 0.89
- **Peeking:** stopping at the first weekly p < 0.05 would give a 17% false-alarm rate. An O'Brien-Fleming boundary keeps it at 5%.

## Methods

1. **Unit of analysis = dome.** Weekly records are averaged per dome for the baseline and the analysis window. Plants and weeks are not replicates.
2. **CUPED / ANCOVA:** `trial_mean ~ recipe + baseline_mean + polyhouse`, using statsmodels OLS. It's compared with Welch's t-test on trial means and with difference-in-differences.
3. **Multiple comparisons:** Holm correction across the 3 recipe-vs-control tests for each metric.
4. **Factorial:** a two-way ANCOVA (`K/N * K/Ca + baseline + polyhouse`) with a Type II ANOVA, partial η², and adjusted cell means for the interaction plot.
5. **Guardrails:** one-sided 95% non-inferiority bounds against fixed margins. The result can be pass, fail or inconclusive.
6. **Bayesian:** a normal posterior with a flat prior, giving P(gain > 0) and P(gain > break-even) by simulation.
7. **Sequential:** the cumulative z statistic week by week. The O'Brien-Fleming constant, and the naive peeking false-positive rate, come from 200,000 Brownian-motion simulations.
8. **Heterogeneity:** recipe B's effect estimated in each polyhouse, plus a recipe × polyhouse F test.
9. **Power:** the smallest detectable effect as a function of domes per recipe, with and without the baseline (`√(1 − ρ²)`). The dashboard has an interactive version.

## Files

| File | What it is |
|---|---|
| `make_trial_data.py` | Makes `data/trial_weekly.csv`: 32 domes × 16 weeks |
| `analyze_trial.py` | All the statistics above. Writes `results/` |
| `embed_results.py` | Puts `trial_results.json` into the dashboard page |
| `results/trial_results.json` | Everything the dashboard shows |
| `results/results_by_metric.csv` | Every metric × recipe: estimates, CIs, raw/DiD/CUPED p-values, Holm p, guardrail status |
| `results/anova_marketable_yield.csv` | Factorial ANOVA table for the primary metric |

## Run it

```bash
pip install -r requirements.txt
python make_trial_data.py --out data/trial_weekly.csv
python analyze_trial.py --data data/trial_weekly.csv --out results
python embed_results.py results/trial_results.json ../nutrition-ab-test.html
```
