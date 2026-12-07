"""
analyze_trial.py
Statistical analysis of the nutrient recipe A/B trial (K/N and K/Ca ratios in tomato).

Unit of analysis: the dome. Weekly records are averaged per dome over the baseline (weeks 1-6)
and over the analysis window (weeks 10-16), so plants or weeks are never treated as independent
replicates (no pseudo-replication).

What it computes
  1. Randomization check   baseline means by recipe, ANOVA across recipes, standardized differences
  2. Primary metric        marketable yield, each recipe against the control A:
                             - plain Welch t-test on trial-period means
                             - difference-in-differences (change from baseline)
                             - CUPED / ANCOVA: trial mean ~ recipe + baseline + polyhouse block
                           with 95% CIs, Holm correction for 3 comparisons and Cohen's d
  3. Variance reduction    how much the baseline shrinks the standard error, in "extra domes"
  4. Factorial ANOVA       K/N x K/Ca two-way ANCOVA (Type II), partial eta squared, adjusted cell means
  5. Secondary metrics     total yield, fruit weight, Brix, stem growth
     and guardrails        blossom-end rot and marketable % with non-inferiority margins
  6. Bayesian view         probability each recipe beats A and probability it pays for itself
  7. Peeking               cumulative z by week against an O'Brien-Fleming boundary
  8. Heterogeneity         recipe effect by polyhouse and a recipe x polyhouse interaction test
  9. Assumptions           Shapiro-Wilk and Levene on residuals, residual and Q-Q points
 10. Power                 smallest detectable effect by domes per recipe, with and without CUPED
 11. Economics             net Rs per m2 per week and per acre per season, P(net > 0)

Run
  python analyze_trial.py --data data/trial_weekly.csv --out results

Needs: python 3.9+, numpy, pandas, scipy, statsmodels
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

CONTROL, ARMS = "A", ["B", "C", "D"]
PRE = (1, 6)
POST = (10, 16)
ALPHA = 0.05
PRICE = 20.0                 # Rs per kg of marketable fruit (farm-gate)
ACRE_M2, SEASON_WEEKS = 4047, 30
SEED = 7
METRICS = {  # key: column, label, unit, decimals, higher is better, role, guardrail margin
    "mkt": ("marketable_yield_kg_m2", "Marketable yield", "kg/m² per week", 3, True, "primary", None),
    "total": ("total_yield_kg_m2", "Total yield", "kg/m² per week", 3, True, "secondary", None),
    "fw": ("fruit_weight_g", "Average fruit weight", "g", 1, True, "secondary", None),
    "brix": ("brix", "Brix", "°Bx", 2, True, "secondary", None),
    "stem": ("stem_growth_cm", "Stem growth", "cm per week", 1, None, "secondary", None),
    "ber": ("ber_pct", "Blossom-end rot", "% of fruit", 2, False, "guardrail", 1.0),
    "mktpct": ("marketable_pct", "Marketable share", "% of fruit", 2, True, "guardrail", -1.5),
}


def dome_table(df, col):
    pre = df[df.week.between(*PRE)].groupby("dome")[col].mean().rename("pre")
    post = df[df.week.between(*POST)].groupby("dome")[col].mean().rename("post")
    info = df.groupby("dome")[["polyhouse", "recipe", "k_n_ratio", "k_ca_ratio"]].first()
    t = info.join(pre).join(post).reset_index()
    t["KN"] = (t.k_n_ratio > 1.8).astype(int)
    t["KCA"] = (t.k_ca_ratio > 1.4).astype(int)
    t["change"] = t.post - t.pre
    return t


def welch(a, b):
    """Difference b - a with Welch CI and p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    dfw = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    d = b.mean() - a.mean()
    tq = stats.t.ppf(1 - ALPHA / 2, dfw)
    return dict(est=d, se=se, lo=d - tq * se, hi=d + tq * se, p=2 * stats.t.sf(abs(d / se), dfw), df=dfw)


def ancova(t):
    m = smf.ols("post ~ C(recipe, Treatment('A')) + pre + C(polyhouse)", data=t).fit()
    out = {}
    for arm in ARMS:
        k = f"C(recipe, Treatment('A'))[T.{arm}]"
        lo, hi = m.conf_int(alpha=ALPHA).loc[k]
        out[arm] = dict(est=m.params[k], se=m.bse[k], lo=lo, hi=hi, p=m.pvalues[k], df=m.df_resid)
    return m, out


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/trial_weekly.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.data)
    rng = np.random.default_rng(SEED)
    res = {"metrics": {}, "anova": {}, "cells": {}}

    recipes = df.groupby("recipe")[["k_n_ratio", "k_ca_ratio"]].first()
    cost = df[df.week.between(*POST)].groupby("recipe")["fertilizer_cost_rs_m2"].mean()

    # ---------------- per metric ----------------
    for key, (col, label, unit, dec, hib, role, margin) in METRICS.items():
        t = dome_table(df, col)
        ctrl_post = t[t.recipe == CONTROL].post.mean()
        model, anc = ancova(t)
        raw = {arm: welch(t[t.recipe == CONTROL].post, t[t.recipe == arm].post) for arm in ARMS}
        did = {arm: welch(t[t.recipe == CONTROL].change, t[t.recipe == arm].change) for arm in ARMS}
        holm = multipletests([anc[arm]["p"] for arm in ARMS], alpha=ALPHA, method="holm")[1]
        sd_pooled = np.sqrt(t.groupby("recipe").post.var(ddof=1).mean())
        arms = {}
        for i, arm in enumerate(ARMS):
            e = anc[arm]
            g = dict(raw={k: r(v) for k, v in raw[arm].items()}, did={k: r(v) for k, v in did[arm].items()},
                     cuped={k: r(v) for k, v in e.items()}, p_holm=r(holm[i]),
                     pct=r(e["est"] / ctrl_post * 100, 2), pct_lo=r(e["lo"] / ctrl_post * 100, 2), pct_hi=r(e["hi"] / ctrl_post * 100, 2),
                     cohen_d=r(e["est"] / sd_pooled, 2),
                     p_better=r(stats.norm.sf(0, e["est"], e["se"]) if hib is not False else stats.norm.cdf(0, e["est"], e["se"]), 4),
                     var_reduction=r(1 - (e["se"] / raw[arm]["se"]) ** 2, 3), dome_equiv=r((raw[arm]["se"] / e["se"]) ** 2, 2))
            if margin is not None:      # guardrail: non-inferiority with a one-sided 95% bound
                one = stats.t.ppf(0.95, e["df"])
                bound = e["est"] + one * e["se"] if margin > 0 else e["est"] - one * e["se"]
                worse_beyond = (e["est"] > margin) if margin > 0 else (e["est"] < margin)
                safe = (bound < margin) if margin > 0 else (bound > margin)
                g["guardrail"] = dict(margin=margin, bound=r(bound), status="pass" if safe else ("fail" if worse_beyond else "inconclusive"))
            arms[arm] = g
        # balance on this metric at baseline
        bal = {rec: dict(pre=r(t[t.recipe == rec].pre.mean()), sd=r(t[t.recipe == rec].pre.std(ddof=1))) for rec in "ABCD"}
        sdp = np.sqrt(t.groupby("recipe").pre.var(ddof=1).mean())
        for rec in ARMS:
            bal[rec]["smd"] = r((bal[rec]["pre"] - bal["A"]["pre"]) / sdp, 3)
        f_pre = stats.f_oneway(*[t[t.recipe == rec].pre for rec in "ABCD"])
        res["metrics"][key] = dict(label=label, unit=unit, dec=dec, higher_better=hib, role=role,
                                   control_post=r(ctrl_post), control_pre=r(t[t.recipe == CONTROL].pre.mean()),
                                   arms=arms, balance=dict(by_recipe=bal, anova_p=r(f_pre.pvalue)),
                                   r_pre_post=r(np.corrcoef(t.pre, t.post)[0, 1], 3), model_r2=r(model.rsquared, 3))
        # factorial ANCOVA
        fm = smf.ols("post ~ C(KN) * C(KCA) + pre + C(polyhouse)", data=t).fit()
        av = anova_lm(fm, typ=2)
        ss_res = av.loc["Residual", "sum_sq"]
        names = {"C(KN)": "K/N ratio", "C(KCA)": "K/Ca ratio", "C(KN):C(KCA)": "K/N × K/Ca", "pre": "Baseline (covariate)", "C(polyhouse)": "Polyhouse (block)", "Residual": "Residual"}
        res["anova"][key] = [dict(term=names[k], df=r(row.df, 0), ss=r(row.sum_sq, 6), f=r(row.F, 3), p=r(row["PR(>F)"], 5),
                                  eta_p=None if k == "Residual" else r(row.sum_sq / (row.sum_sq + ss_res), 3)) for k, row in av.iterrows()]
        grid = pd.DataFrame([dict(KN=kn, KCA=kc, pre=t.pre.mean(), polyhouse=p) for kn in (0, 1) for kc in (0, 1) for p in sorted(t.polyhouse.unique())])
        grid["fit"] = fm.predict(grid)
        cm = grid.groupby(["KN", "KCA"]).fit.mean()
        se_cell = np.sqrt(fm.scale / 8)
        res["cells"][key] = [dict(KN=int(kn), KCA=int(kc), mean=r(v), lo=r(v - 1.96 * se_cell), hi=r(v + 1.96 * se_cell)) for (kn, kc), v in cm.items()]

        if key == "mkt":
            prim_t, prim_model = t, model

    res["dome_pts"] = [[r(a_), r(b_), rc, d] for a_, b_, rc, d in prim_t[["pre", "post", "recipe", "dome"]].itertuples(index=False)]

    # ---------------- weekly series ----------------
    weekly = {}
    for key, (col, *_rest) in METRICS.items():
        g = df.groupby(["recipe", "week"])[col].agg(["mean", "std", "count"]).reset_index()
        weekly[key] = {rec: dict(mean=[r(v) for v in g[g.recipe == rec]["mean"]], se=[r(s / np.sqrt(n)) for s, n in zip(g[g.recipe == rec]["std"], g[g.recipe == rec]["count"])]) for rec in "ABCD"}
    res["weekly"] = weekly
    res["weeks"] = sorted(df.week.unique().tolist())
    res["week_start"] = df.groupby("week").week_start.first().tolist()

    # ---------------- layout ----------------
    lay = df.groupby("dome")[["polyhouse", "recipe"]].first().reset_index()
    res["layout"] = [dict(dome=d, polyhouse=p, recipe=rc) for d, p, rc in lay[["dome", "polyhouse", "recipe"]].itertuples(index=False)]

    # ---------------- peeking (B vs A, primary) ----------------
    looks, info = [], []
    for end in range(POST[0], POST[1] + 1):
        sub = df[df.week.between(POST[0], end)].groupby("dome").marketable_yield_kg_m2.mean().rename("post")
        tt = prim_t.drop(columns=["post"]).join(sub, on="dome")
        _, an = ancova(tt)
        looks.append(dict(week=end, z=r(an["B"]["est"] / an["B"]["se"], 3), p=r(an["B"]["p"], 5), pct=r(an["B"]["est"] / tt[tt.recipe == "A"].post.mean() * 100, 2)))
        info.append(end - POST[0] + 1)
    frac = np.array(info) / info[-1]
    sims = rng.standard_normal((200000, len(frac)))
    incr = np.diff(np.concatenate([[0], frac]))
    paths = np.cumsum(sims * np.sqrt(incr), axis=1) / np.sqrt(frac)          # standardized Z_k under H0
    stat = np.max(np.abs(paths) * np.sqrt(frac), axis=1)                      # OBF: reject if |Z_k| > c / sqrt(t_k)
    c = float(np.quantile(stat, 1 - ALPHA))
    naive_fp = float(np.mean(np.max(np.abs(paths), axis=1) > stats.norm.ppf(1 - ALPHA / 2)))
    for lk, f in zip(looks, frac):
        lk["obf"] = r(c / np.sqrt(f), 3)
    res["peeking"] = dict(looks=looks, naive=r(stats.norm.ppf(1 - ALPHA / 2), 3), obf_c=r(c, 3), naive_false_positive=r(naive_fp, 3))

    # ---------------- heterogeneity (B vs A by polyhouse) ----------------
    t = prim_t.copy()
    theta = prim_model.params["pre"]
    t["adj"] = t.post - theta * (t.pre - t.pre.mean())
    sd_res = np.sqrt(prim_model.scale)
    tq = stats.t.ppf(1 - ALPHA / 2, prim_model.df_resid)
    het = []
    for ph, g in t.groupby("polyhouse"):
        d = g[g.recipe == "B"].adj.mean() - g[g.recipe == "A"].adj.mean()
        se = sd_res * np.sqrt(1 / 2 + 1 / 2)
        ctrl = g[g.recipe == "A"].adj.mean()
        het.append(dict(polyhouse=ph, est=r(d), lo=r(d - tq * se), hi=r(d + tq * se), pct=r(d / ctrl * 100, 2)))
    full = smf.ols("post ~ C(recipe) * C(polyhouse) + pre", data=t).fit()
    base = smf.ols("post ~ C(recipe) + C(polyhouse) + pre", data=t).fit()
    cmp = anova_lm(base, full)
    res["heterogeneity"] = dict(by_polyhouse=het, interaction_p=r(cmp["Pr(>F)"].iloc[1], 4), interaction_f=r(cmp["F"].iloc[1], 3))

    # ---------------- assumptions ----------------
    resid, fitted = prim_model.resid, prim_model.fittedvalues
    sh = stats.shapiro(resid)
    lev = stats.levene(*[resid[t.recipe == rec] for rec in "ABCD"], center="median")
    z = np.sort((resid - resid.mean()) / resid.std(ddof=1))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.375) / (len(z) + 0.25))
    res["assumptions"] = dict(shapiro_w=r(sh.statistic, 3), shapiro_p=r(sh.pvalue, 4), levene_p=r(lev.pvalue, 4),
                              resid_fitted=[[r(f), r(e), rc] for f, e, rc in zip(fitted, resid, t.recipe)],
                              qq=[[r(a, 3), r(b, 3)] for a, b in zip(q, z)])

    # ---------------- power ----------------
    m_A = res["metrics"]["mkt"]["control_post"]
    base_m = smf.ols("post ~ C(recipe) + C(polyhouse)", data=t).fit()
    sd_post = float(np.sqrt(base_m.scale))
    rho = float(np.corrcoef(base_m.resid, smf.ols("pre ~ C(recipe) + C(polyhouse)", data=t).fit().resid)[0, 1])
    zz = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.8)
    curve = []
    for n in range(2, 25):
        mde_raw = zz * sd_post * np.sqrt(2 / n) / m_A * 100
        mde_cuped = zz * sd_post * np.sqrt(1 - rho ** 2) * np.sqrt(2 / n) / m_A * 100
        curve.append(dict(n=n, raw=r(mde_raw, 2), cuped=r(mde_cuped, 2)))
    res["power"] = dict(sd_post=r(sd_post, 4), rho=r(rho, 3), mean_control=r(m_A, 4), curve=curve, alpha=ALPHA, power=0.8)

    # ---------------- economics ----------------
    eco = {}
    for arm in ARMS:
        e = res["metrics"]["mkt"]["arms"][arm]["cuped"]
        dcost = float(cost[arm] - cost[CONTROL])
        draws = rng.normal(e["est"], e["se"], 200000) * PRICE - dcost
        eco[arm] = dict(extra_cost=r(dcost, 2), extra_revenue=r(e["est"] * PRICE, 2), net=r(e["est"] * PRICE - dcost, 2),
                        net_lo=r(e["lo"] * PRICE - dcost, 2), net_hi=r(e["hi"] * PRICE - dcost, 2), p_net_pos=r(np.mean(draws > 0), 4),
                        break_even_kg=r(dcost / PRICE, 4), per_acre_season=r((e["est"] * PRICE - dcost) * ACRE_M2 * SEASON_WEEKS, 0))
    res["economics"] = dict(price=PRICE, acre_m2=ACRE_M2, season_weeks=SEASON_WEEKS, by_arm=eco)

    # ---------------- decision ----------------
    ok = []
    for arm in ARMS:
        a_ = res["metrics"]["mkt"]["arms"][arm]
        guards = [res["metrics"][g]["arms"][arm]["guardrail"]["status"] for g in ("ber", "mktpct")]
        if a_["p_holm"] < ALPHA and a_["cuped"]["est"] > 0 and all(s == "pass" for s in guards):
            ok.append((eco[arm]["p_net_pos"], arm))
    res["decision"] = dict(winner=max(ok)[1] if ok else CONTROL, candidates=[x[1] for x in sorted(ok, reverse=True)])

    res["meta"] = dict(generated_at=datetime.now().isoformat(timespec="seconds"), n_domes=int(df.dome.nunique()),
                       n_polyhouses=int(df.polyhouse.nunique()), domes_per_recipe=int(df.dome.nunique() // 4),
                       weeks=int(df.week.max()), pre=list(PRE), post=list(POST), adjustment=[PRE[1] + 1, POST[0] - 1],
                       start=df.week_start.min(), end=df.week_start.max(), alpha=ALPHA, dome_area=float(df.area_m2.iloc[0]),
                       recipes={rc: dict(kn=float(recipes.loc[rc, "k_n_ratio"]), kca=float(recipes.loc[rc, "k_ca_ratio"]), cost=r(cost[rc], 2)) for rc in "ABCD"})

    (out / "trial_results.json").write_text(json.dumps(res, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    rows = []
    for key, m in res["metrics"].items():
        for arm, g in m["arms"].items():
            rows.append(dict(metric=m["label"], unit=m["unit"], recipe=arm, vs="A", estimate=g["cuped"]["est"], ci_low=g["cuped"]["lo"], ci_high=g["cuped"]["hi"],
                             pct=g["pct"], p=g["cuped"]["p"], p_holm=g["p_holm"], raw_estimate=g["raw"]["est"], raw_p=g["raw"]["p"],
                             did_estimate=g["did"]["est"], did_p=g["did"]["p"], cohen_d=g["cohen_d"], p_better=g["p_better"],
                             guardrail=g.get("guardrail", {}).get("status", "")))
    pd.DataFrame(rows).to_csv(out / "results_by_metric.csv", index=False)
    pd.DataFrame(res["anova"]["mkt"]).to_csv(out / "anova_marketable_yield.csv", index=False)

    # console summary
    p = res["metrics"]["mkt"]
    print(f"Balance (baseline marketable yield) ANOVA p = {p['balance']['anova_p']}")
    for arm in ARMS:
        g = p["arms"][arm]
        print(f"  {arm} vs A: raw {g['raw']['est']:+.4f} (p {g['raw']['p']:.3f}) | DiD {g['did']['est']:+.4f} (p {g['did']['p']:.3f}) | "
              f"CUPED {g['cuped']['est']:+.4f} = {g['pct']:+.1f}% [{g['pct_lo']:+.1f}, {g['pct_hi']:+.1f}] p {g['cuped']['p']:.4f} Holm {g['p_holm']:.4f} | "
              f"var.red {g['var_reduction']:.0%} | BER {res['metrics']['ber']['arms'][arm]['guardrail']['status']} | net Rs {eco[arm]['net']:+.2f}/m2/wk P(net>0) {eco[arm]['p_net_pos']:.2f}")
    for row in res["anova"]["mkt"]:
        print(f"  ANOVA {row['term']:22s} F {row['f']} p {row['p']} eta_p {row['eta_p']}")
    print(f"Decision: {res['decision']}; peeking naive false-positive rate {res['peeking']['naive_false_positive']}; OBF c {res['peeking']['obf_c']}")
    print(f"Shapiro p {res['assumptions']['shapiro_p']}, Levene p {res['assumptions']['levene_p']}, heterogeneity p {res['heterogeneity']['interaction_p']}, rho {res['power']['rho']}")


if __name__ == "__main__":
    main()
