"""Primary statistical analysis for all 432 episodes (RQ1, RQ2, RQ3, and sensitivity checks).

Usage:
    python analysis/analyze.py

Methodology:
  - Unit of analysis: one 300-step episode (421 completed episodes primary; all 432 incl.
    11 Qwen3.5-4B model failures in sensitivity checks).
  - Cost outcomes are modeled on the log scale (reported as geometric-mean ratios exp(beta)).
  - Contrasts are estimated via full-rank OLS with matched-set fixed effects (shared random
    seeds within game x replicate blocks), GPU-node fixed effects, HC3 robust SEs, and
    Holm-Bonferroni multiple-testing adjustments.
  - Energy-cooperation associations (RQ3) are evaluated both pooled across models and
    stratified within each (model x game x thinking) cell to expose Simpson's paradox.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

# =============================================================================
# 1. Paths, Factor Orders & Outcome Definitions
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/episodes.csv"
OUT = ROOT / "data/results"

MODELS = ["qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"]
LANGS = ["ar", "es", "fr", "nl", "zh"]
COST_OUTCOMES = {
    "gpu_energy_kwh": "GPU energy",
    "active_seconds": "Inference-active time",
    "prompt_tokens_per_request": "Prompt tokens per request",
    "completion_tokens": "Generated tokens",
}


# =============================================================================
# 2. Data Loading & Full-Rank OLS Helper
# =============================================================================

def load():
    """Load data/episodes.csv and construct matched-set fixed-effect identifiers."""
    d = pd.read_csv(DATA)
    d["thinking"] = d["thinking"].astype(bool).astype(int)
    d["model_key"] = pd.Categorical(d["model_key"], MODELS)
    d["cluster"] = d["model_key"].astype(str) + "|" + d["game"] + "|" + d["replicate"].astype(str)
    d["cell_mgt"] = d["model_key"].astype(str) + "|" + d["game"] + "|" + d["thinking"].astype(str)
    d["cell_mgl"] = d["model_key"].astype(str) + "|" + d["game"] + "|" + d["language"]
    d["set_lang"] = d["cell_mgt"] + "|" + d["replicate"].astype(str)   # 6 languages sharing seeds
    d["set_think"] = d["cell_mgl"] + "|" + d["replicate"].astype(str)  # thinking on/off pair
    return d


def fit(formula, data, clustered=False):
    """Fit full-rank OLS with HC3 SEs (primary) or block-clustered SEs (sensitivity)."""
    model = smf.ols(formula, data)
    rank = np.linalg.matrix_rank(model.exog)
    if rank != model.exog.shape[1]:
        raise ValueError(f"Rank-deficient design ({rank} < {model.exog.shape[1]}): {formula}")
    if clustered:
        groups = pd.factorize(data["cluster"])[0]
        return smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return smf.ols(formula, data).fit(cov_type="HC3")


def ratio_rows(result, terms, labels, extra):
    """Exponentiate log-linear coefficients to relative ratios with 95% CIs and Holm p-values."""
    ci = result.conf_int()
    rows = [
        {
            **extra,
            "contrast": label,
            "ratio": np.exp(result.params[t]),
            "ci_low": np.exp(ci.loc[t, 0]),
            "ci_high": np.exp(ci.loc[t, 1]),
            "p": result.pvalues[t],
        }
        for t, label in zip(terms, labels)
    ]
    holm = multipletests([r["p"] for r in rows], method="holm")[1]
    for row, p in zip(rows, holm):
        row["p_holm"] = p
    return rows


# =============================================================================
# 3. RQ1: Interface Language Effects on Computational Cost & GPU Energy
# =============================================================================

def rq1(c):
    """Estimate language vs. English cost ratios (pooled and per-model heterogeneity)."""
    rows = []
    for y, name in COST_OUTCOMES.items():
        r = fit(f"np.log({y}) ~ C(set_lang) + C(host) + C(language, Treatment('en'))", c)
        terms = [f"C(language, Treatment('en'))[T.{lang}]" for lang in LANGS]
        rows += ratio_rows(r, terms, LANGS, {"outcome": name, "n": int(r.nobs), "clusters": c["cluster"].nunique()})

    per_model = []
    for m in MODELS:
        s = c[c["model_key"] == m]
        r = fit("np.log(gpu_energy_kwh) ~ C(set_lang) + C(host) + C(language, Treatment('en'))", s)
        per_model += ratio_rows(
            r,
            [f"C(language, Treatment('en'))[T.{lang}]" for lang in LANGS],
            LANGS,
            {"outcome": "GPU energy", "model": m, "n": int(r.nobs)},
        )
    return pd.DataFrame(rows), pd.DataFrame(per_model)


# =============================================================================
# 4. RQ2: Explicit Reasoning, Model Size & Deployment Profile Efficiency
# =============================================================================

def rq2(c):
    """Estimate reasoning ON/OFF multipliers per model, per model x game, and paired Wilcoxon."""
    rows, by_game = [], []
    for y, name in {**COST_OUTCOMES, "mean_gpu_power_w": "Mean GPU power"}.items():
        r = fit(f"np.log({y}) ~ C(set_think) + C(host) + C(model_key):thinking", c)
        rows += ratio_rows(r, [f"C(model_key)[{m}]:thinking" for m in MODELS], MODELS, {"outcome": name, "n": int(r.nobs)})

        c2 = c.assign(mg=c["model_key"].astype(str) + "|" + c["game"])
        r = fit(f"np.log({y}) ~ C(set_think) + C(host) + C(mg):thinking", c2)
        levels = [f"{m}|{g}" for m in MODELS for g in ("pd", "cc")]
        by_game += ratio_rows(r, [f"C(mg)[{lv}]:thinking" for lv in levels], levels, {"outcome": name, "n": int(r.nobs)})

    # Matched on/off pairs sharing (model, game, language, replicate).
    p = c.pivot_table(
        index=["model_key", "game", "language", "replicate"],
        columns="thinking",
        values="gpu_energy_kwh",
        observed=True,
    ).dropna()
    pairs = (p[1] > p[0]).groupby(level=["model_key", "game"], observed=True).agg(["sum", "size"])
    wilcoxon = {m: stats.wilcoxon(np.log(p.loc[m][1] / p.loc[m][0])).pvalue for m in MODELS}
    return pd.DataFrame(rows), pd.DataFrame(by_game), pairs, wilcoxon


def models_family(c):
    """Compute geometric-mean episode energy, Qwen/Gemma matched-pair ratios, and Wh/1k tokens."""
    cells = (
        c.groupby(["model_key", "game", "thinking"], observed=True)["gpu_energy_kwh"]
        .apply(
            lambda s: pd.Series({
                "n": len(s),
                "geo_wh": 1000 * np.exp(np.log(s).mean()),
                "ci_low": 1000 * np.exp(np.log(s).mean() - stats.t.ppf(0.975, len(s) - 1) * np.log(s).std(ddof=1) / np.sqrt(len(s))),
                "ci_high": 1000 * np.exp(np.log(s).mean() + stats.t.ppf(0.975, len(s) - 1) * np.log(s).std(ddof=1) / np.sqrt(len(s))),
            })
        )
        .unstack()
    )

    keys = ["game", "thinking", "language", "replicate"]
    rows = []
    for tier, (q, gm) in {
        "small": ("qwen3.5-4b", "gemma4-e4b"),
        "medium": ("qwen3.5-9b", "gemma4-12b"),
        "large": ("qwen3.5-27b", "gemma4-31b"),
    }.items():
        a = c[c["model_key"] == q].set_index(keys)["gpu_energy_kwh"]
        b = c[c["model_key"] == gm].set_index(keys)["gpu_energy_kwh"]
        lr = np.log(a / b).dropna()
        t = stats.ttest_1samp(lr, 0)
        lo, hi = t.confidence_interval()
        rows.append({
            "tier": tier,
            "contrast": f"{q} / {gm}",
            "pairs": len(lr),
            "ratio": np.exp(lr.mean()),
            "ci_low": np.exp(lo),
            "ci_high": np.exp(hi),
            "p": t.pvalue,
        })
    family = pd.DataFrame(rows)
    family["p_holm"] = multipletests(family["p"], method="holm")[1]

    efficiency = (
        c.groupby(["model_key", "game", "thinking"], observed=True)
        .apply(lambda s: 1e6 * s["gpu_energy_kwh"].sum() / s["completion_tokens"].sum(), include_groups=False)
        .rename("wh_per_1k_generated_tokens")
        .unstack()
    )
    return cells, family, efficiency


# =============================================================================
# 5. RQ3: Behavioral Outcomes, Reasoning Effects & Simpson's Paradox
# =============================================================================

def rq3(c):
    """Estimate reasoning/language effects on cooperation and pooled vs. stratified energy links."""
    effects, assoc = [], []
    for game, y in (("cc", "collective_return"), ("pd", "collective_return"), ("pd", "pd_cooperation_share")):
        s = c[(c["game"] == game) & c[y].notna()]
        r = fit(f"{y} ~ C(set_think) + C(host) + C(model_key):thinking", s)
        ci = r.conf_int()
        rows = [
            {
                "game": game,
                "outcome": y,
                "model": m,
                "on_minus_off": r.params[t],
                "ci_low": ci.loc[t, 0],
                "ci_high": ci.loc[t, 1],
                "p": r.pvalues[t],
                "n": int(r.nobs),
            }
            for m in MODELS
            for t in [f"C(model_key)[{m}]:thinking"]
        ]
        holm = multipletests([x["p"] for x in rows], method="holm")[1]
        effects += [{**x, "p_holm": p} for x, p in zip(rows, holm)]

        # Within-cell slope of outcome on log GPU energy + pooled vs. stratified Spearman rho.
        r = fit(f"{y} ~ np.log(gpu_energy_kwh) + C(set_lang) + C(host)", s)
        t = "np.log(gpu_energy_kwh)"
        pooled = stats.spearmanr(s["gpu_energy_kwh"], s[y])
        within = [stats.spearmanr(g["gpu_energy_kwh"], g[y]).statistic for _, g in s.groupby("cell_mgt") if g[y].nunique() > 1]
        assoc.append({
            "game": game,
            "outcome": y,
            "slope_per_log_energy": r.params[t],
            "ci_low": r.conf_int().loc[t, 0],
            "ci_high": r.conf_int().loc[t, 1],
            "p": r.pvalues[t],
            "n": int(r.nobs),
            "spearman_pooled": pooled.statistic,
            "spearman_within_cell_median": float(np.median(within)),
        })

    language = []
    for game, y in (("cc", "collective_return"), ("pd", "collective_return"), ("pd", "pd_cooperation_share")):
        s = c[(c["game"] == game) & c[y].notna()]
        r = fit(f"{y} ~ C(set_lang) + C(host) + C(language, Treatment('en'))", s)
        ci = r.conf_int()
        rows = [
            {
                "game": game,
                "outcome": y,
                "language": lang,
                "diff_vs_en": r.params[t],
                "ci_low": ci.loc[t, 0],
                "ci_high": ci.loc[t, 1],
                "p": r.pvalues[t],
            }
            for lang in LANGS
            for t in [f"C(language, Treatment('en'))[T.{lang}]"]
        ]
        holm = multipletests([x["p"] for x in rows], method="holm")[1]
        language += [{**x, "p_holm": p} for x, p in zip(rows, holm)]

    return pd.DataFrame(effects), pd.DataFrame(assoc), pd.DataFrame(language)


# =============================================================================
# 6. Robustness & Sensitivity Checks
# =============================================================================

def sensitivity(d, c):
    """Run all-432 (incl. failures), no-host-FE, block-clustered SE, and GPU-node Wald checks."""
    rows = []
    specs = [
        (d, "np.log(gpu_energy_kwh) ~ C(set_think) + C(host) + C(model_key):thinking", MODELS,
         lambda m: f"C(model_key)[{m}]:thinking", False, "thinking, all 432 incl. failures (energy spent)"),
        (d, "np.log(gpu_energy_kwh) ~ C(set_lang) + C(host) + C(language, Treatment('en'))", LANGS,
         lambda l: f"C(language, Treatment('en'))[T.{l}]", False, "language, all 432 incl. failures (energy spent)"),
        (c, "np.log(gpu_energy_kwh) ~ C(set_think) + C(model_key):thinking", MODELS,
         lambda m: f"C(model_key)[{m}]:thinking", False, "thinking, no host effects"),
        (c, "np.log(gpu_energy_kwh) ~ C(set_lang) + C(language, Treatment('en'))", LANGS,
         lambda l: f"C(language, Treatment('en'))[T.{l}]", False, "language, no host effects"),
        (c, "np.log(gpu_energy_kwh) ~ C(set_think) + C(host) + C(model_key):thinking", MODELS,
         lambda m: f"C(model_key)[{m}]:thinking", True, "thinking, cluster-robust (original plan)"),
        (c, "np.log(gpu_energy_kwh) ~ C(set_lang) + C(host) + C(language, Treatment('en'))", LANGS,
         lambda l: f"C(language, Treatment('en'))[T.{l}]", True, "language, cluster-robust (original plan)"),
    ]
    for df, formula, labels, term_fn, clustered, label in specs:
        r = fit(formula, df, clustered=clustered)
        rows += ratio_rows(r, [term_fn(x) for x in labels], labels, {"analysis": label})

    host = fit("np.log(gpu_energy_kwh) ~ C(set_lang) + C(language) + C(host)", c)
    host_terms = [t for t in host.params.index if t.startswith("C(host)")]
    joint = host.wald_test(" , ".join(f"{t} = 0" for t in host_terms), scalar=True)
    host_summary = {
        "host_terms": {t: float(np.exp(host.params[t])) for t in host_terms},
        "host_joint_wald_p": float(joint.pvalue),
    }
    return pd.DataFrame(rows), host_summary


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    c = d[d["status"] == "complete"].copy()

    failures = d.groupby(["model_key", "game", "thinking"], observed=True)["status"].apply(lambda s: (s != "complete").sum())
    lang, lang_model = rq1(c)
    think, think_game, pairs, wilcoxon = rq2(c)
    cells, family, efficiency = models_family(c)
    effects, assoc, lang_outcome = rq3(c)
    sens, host = sensitivity(d, c)

    outputs = {
        "rq1_language": lang,
        "rq1_language_by_model": lang_model,
        "rq2_thinking": think,
        "rq2_thinking_by_game": think_game,
        "rq2_pairs_on_higher": pairs,
        "models_energy_cells": cells,
        "models_family_ratio": family,
        "models_wh_per_1k_tokens": efficiency,
        "rq3_thinking_effect": effects,
        "rq3_energy_association": assoc,
        "rq3_language_effect": lang_outcome,
        "sensitivity": sens,
        "failures": failures,
    }
    for name, frame in outputs.items():
        frame.to_csv(OUT / f"{name}.csv")

    (OUT / "extras.json").write_text(
        json.dumps(
            {"wilcoxon_thinking_energy_p": wilcoxon, **host, "n_complete": len(c), "n_total": len(d)},
            indent=2,
        )
        + "\n"
    )

    pd.set_option("display.width", 220)
    for name in ("rq1_language", "rq2_thinking", "models_family_ratio", "rq3_thinking_effect", "rq3_energy_association"):
        print(f"\n== {name}\n", pd.read_csv(OUT / f"{name}.csv", index_col=0).round(4).to_string())


if __name__ == "__main__":
    main()
