"""
make_trial_data.py
Makes sample data for a nutrient recipe A/B trial in tomato polyhouses.

All values come from a seeded random generator. They are realistic in shape but do not
come from any farm or company.

Trial design
  - 4 polyhouses (blocks) x 8 domes = 32 domes, 500 m2 each, one tomato variety
  - 2 x 2 factorial of nutrient ratios, 4 recipes, 2 domes of each recipe per polyhouse,
    assigned at random within each polyhouse (randomized complete block design)
        A  K/N 1.6  K/Ca 1.2   current recipe (control)
        B  K/N 2.0  K/Ca 1.2   more potassium relative to nitrogen
        C  K/N 1.6  K/Ca 1.6   more potassium relative to calcium
        D  K/N 2.0  K/Ca 1.6   both
  - Weeks 1-6: baseline, every dome on recipe A
    Weeks 7-16: trial; plants adjust over weeks 7-9, the analysis window is weeks 10-16

How the recipes act in the generator (the "truth" the analysis has to recover)
  - Higher K/N: a modest yield gain (about +4.5%), slightly heavier fruit, higher Brix, a little
    slower stem growth
    (the plant turns more generative)
  - Higher K/Ca: slightly more yield and Brix, but more blossom-end rot, because potassium
    competes with calcium uptake. With both ratios high the rot is worse still.
  - Every dome also has its own level (soil, position, plants), every polyhouse its own
    climate, and every week its own noise. That spread is why a baseline helps.

Run
  python make_trial_data.py --out data/trial_weekly.csv
"""
import argparse

import numpy as np
import pandas as pd

RECIPES = {
    "A": dict(kn=1.6, kca=1.2, KN=0, KCA=0),
    "B": dict(kn=2.0, kca=1.2, KN=1, KCA=0),
    "C": dict(kn=1.6, kca=1.6, KN=0, KCA=1),
    "D": dict(kn=2.0, kca=1.6, KN=1, KCA=1),
}
TRUE = dict(yield_kn=0.045, yield_kca=0.01, yield_int=-0.02,      # log effects on total yield
            ber_kn=0.2, ber_kca=1.8, ber_int=0.9,                  # blossom-end rot, percentage points
            fw_kn=0.02, fw_kca=0.005,                              # fruit weight, log
            brix_kn=0.18, brix_kca=0.12,                           # degrees Brix
            stem_kn=-0.8, stem_kca=-0.2,                           # cm per week
            cost_kn=0.12, cost_kca=0.08)                           # Rs per m2 per week
BASE_COST = 1.2          # Rs per m2 per week for recipe A (about Rs 1.5 lakh per acre per season)
YIELD_SCALE = 0.5        # kg/m2 per week at full crop: about 15 kg/m2 over a 30-week harvest season
DOME_AREA = 500.0
PRE_WEEKS, TRIAL_WEEKS, RAMP = 6, 10, 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/trial_weekly.csv")
    ap.add_argument("--start", default="2026-08-03", help="Monday of week 1")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    weeks = PRE_WEEKS + TRIAL_WEEKS
    start = pd.Timestamp(a.start)

    rows = []
    for b in range(4):
        block = f"P{b + 1}"
        block_eff = rng.normal(0, 0.04)
        labels = list("AABBCCDD")
        rng.shuffle(labels)
        for k, rec in enumerate(labels):
            dome = f"{block}-D{k + 1}"
            r = RECIPES[rec]
            u = rng.normal(0, 0.07)                  # dome level (log yield)
            ber0 = max(0.4, rng.normal(1.8, 0.5))
            other0 = rng.normal(6.0, 1.0)
            brix0 = rng.normal(4.6, 0.12)
            stem0 = rng.normal(21.0, 1.0)
            e = 0.0
            for w in range(1, weeks + 1):
                trial = w > PRE_WEEKS
                ramp = 0.0 if not trial else min(1.0, (w - PRE_WEEKS) / RAMP)
                KN, KCA = (r["KN"], r["KCA"]) if trial else (0, 0)
                e = 0.5 * e + rng.normal(0, 0.05)
                crop = YIELD_SCALE * (0.86 + 0.24 * (1 - np.exp(-w / 5)))
                log_eff = ramp * (TRUE["yield_kn"] * KN + TRUE["yield_kca"] * KCA + TRUE["yield_int"] * KN * KCA)
                total = crop * np.exp(u + block_eff + e + log_eff)
                ber = max(0.0, ber0 + ramp * (TRUE["ber_kn"] * KN + TRUE["ber_kca"] * KCA + TRUE["ber_int"] * KN * KCA) + rng.normal(0, 0.6))
                other = max(1.0, other0 + rng.normal(0, 1.0))
                mkt_pct = 100 - ber - other
                fw = 112 * np.exp(0.3 * u + ramp * (TRUE["fw_kn"] * KN + TRUE["fw_kca"] * KCA) + rng.normal(0, 0.03))
                brix = brix0 + ramp * (TRUE["brix_kn"] * KN + TRUE["brix_kca"] * KCA) + rng.normal(0, 0.12)
                stem = stem0 + ramp * (TRUE["stem_kn"] * KN + TRUE["stem_kca"] * KCA) + rng.normal(0, 1.2)
                cost = BASE_COST + (TRUE["cost_kn"] * KN + TRUE["cost_kca"] * KCA if trial else 0.0)
                rows.append(dict(week=w, week_start=(start + pd.Timedelta(weeks=w - 1)).date().isoformat(),
                                 period="baseline" if not trial else ("adjustment" if w <= PRE_WEEKS + RAMP else "analysis"),
                                 polyhouse=block, dome=dome, recipe=rec, k_n_ratio=r["kn"], k_ca_ratio=r["kca"],
                                 recipe_applied="A" if not trial else rec, area_m2=DOME_AREA,
                                 total_yield_kg_m2=round(total, 4), marketable_pct=round(mkt_pct, 2), ber_pct=round(ber, 2),
                                 marketable_yield_kg_m2=round(total * mkt_pct / 100, 4), fruit_weight_g=round(fw, 1),
                                 brix=round(brix, 2), stem_growth_cm=round(stem, 1), fertilizer_cost_rs_m2=round(cost, 2)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} rows: {df['dome'].nunique()} domes x {weeks} weeks -> {a.out}")


if __name__ == "__main__":
    main()
