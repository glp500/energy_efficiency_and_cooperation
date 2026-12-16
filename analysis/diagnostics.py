"""Self-contained regression residual & normality diagnostics for primary energy models.

Usage:
    python analysis/diagnostics.py

Evaluates residual normality (Shapiro-Wilk), heteroscedasticity (Breusch-Pagan), and
matched-pair log-ratio distributions, saving diagnostic plots to ``data/results/diagnostics/``.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze

# =============================================================================
# 1. Diagnostic Plot & Test Helpers
# =============================================================================

OUT = analyze.OUT / "diagnostics"


def diagnose_ols(name, model):
    """Run Shapiro-Wilk and Breusch-Pagan checks and save residual vs. fitted + Q-Q plots."""
    resid = np.asarray(model.resid)
    fitted = np.asarray(model.fittedvalues)
    sw_stat, sw_p = stats.shapiro(resid)
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, model.model.exog)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.4), constrained_layout=True)
    ax1.scatter(fitted, resid, s=14, alpha=0.65, color="#1F6F8B", edgecolors="none")
    ax1.axhline(0.0, color="#000000", ls="--", lw=0.9)
    ax1.set_title(f"{name}: Residuals vs. Fitted")
    ax1.set_xlabel("Fitted log(GPU energy kWh)")
    ax1.set_ylabel("Residual")

    stats.probplot(resid, dist="norm", plot=ax2)
    ax2.set_title(f"{name}: Normal Q-Q")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)

    print(
        f"== {name} (n={int(model.nobs)})\n"
        f"   Shapiro-Wilk W={sw_stat:.4f}, p={sw_p:.4g}\n"
        f"   Breusch-Pagan LM={bp_lm:.2f}, p={bp_p:.4g} (primary inference uses HC3 robust SEs)\n"
    )


# =============================================================================
# 2. Run Diagnostics on Primary RQ1 / RQ2 Models & Paired Log-Ratios
# =============================================================================

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = analyze.load()
    c = d[d["status"] == "complete"].copy()

    formulas = {
        "rq1_language_energy": "np.log(gpu_energy_kwh) ~ C(set_lang) + C(host) + C(language, Treatment('en'))",
        "rq2_thinking_energy": "np.log(gpu_energy_kwh) ~ C(set_think) + C(host) + C(model_key):thinking",
    }
    for name, formula in formulas.items():
        model = smf.ols(formula, c).fit()
        diagnose_ols(name, model)

    pairs = c.pivot_table(
        index=["model_key", "game", "language", "replicate"],
        columns="thinking",
        values="gpu_energy_kwh",
        observed=True,
    ).dropna()
    log_ratio = np.log(pairs[1] / pairs[0]).to_numpy()
    sw_stat, sw_p = stats.shapiro(log_ratio)

    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    ax.hist(log_ratio, bins=24, color="#1F6F8B", alpha=0.75, edgecolor="#000000", lw=0.6)
    ax.axvline(0.0, color="#C81E1E", ls="--", lw=1.0)
    ax.set_title(f"Matched Thinking ON/OFF Log-Energy Ratios (n={len(log_ratio)})")
    ax.set_xlabel("log(E_on / E_off)")
    ax.set_ylabel("Matched pairs")
    fig.savefig(OUT / "thinking_log_ratio_normality.png", dpi=150)
    plt.close(fig)

    print(
        f"== paired thinking log-ratios (n={len(log_ratio)})\n"
        f"   mean={log_ratio.mean():.4f} (geo ratio={np.exp(log_ratio.mean()):.3f}x), "
        f"median={np.median(log_ratio):.4f}, Shapiro-Wilk W={sw_stat:.4f}, p={sw_p:.4g}\n"
        f"   (paired Wilcoxon signed-rank checks reported alongside OLS in results/extras.json)"
    )


if __name__ == "__main__":
    main()
