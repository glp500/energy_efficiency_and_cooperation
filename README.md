# Energy Efficiency and Cooperation in Interactive Multilingual LLM Agents

<p align="center">
  <img src="assets/pipeline_overview.png" alt="Experimental pipeline, factorial design, and NVML GPU-energy measurement boundary" width="100%">
</p>

> **Code, frozen multilingual prompt corpora, 432-episode dataset (75.97 kWh measured GPU energy), statistical analysis, and publication figure pipeline** for *Energy Efficiency and Cooperation in Interactive Multilingual LLM Agents*.

---

## Overview

Evaluating the energy footprint of autonomous LLM agents requires measuring complete interactive tasks rather than isolated single-turn requests. This repository contains the full experimental framework, frozen multilingual prompt corpora, hardware-measured GPU energy dataset, and reproducible statistical/figure scripts across:

- **6 open-weight LLMs** across two deployment families and three size tiers:
  - **Qwen3.5** (`4B` bf16, `9B` bf16, `27B` FP8; MTP-1)
  - **Gemma 4** (`E4B`, `12B`, `31B` int4-QAT; MTP-4)
- **6 interface languages**: English (`en`), Arabic (`ar`), Spanish (`es`), French (`fr`), Dutch (`nl`), and Chinese (`zh`)
- **2 Melting Pot 2.2.0 cooperation games** inside [Hypothetical Minds](https://github.com/locross93/Hypothetical-Minds):
  - **Repeated Prisoner's Dilemma (PD)** — mixed-motive cooperation
  - **Asymmetric Collaborative Cooking (CC)** — common-interest coordination
- **2 explicit reasoning modes** (`thinking` off / on, bounded at 3,000 reasoning tokens) × **3 replicates** = **432 episodes** (421 completed, 11 retained model failures, 41,823 LLM requests, 75.97 kWh NVML GPU energy).

---

## Headline Findings

| Research Question | Key Result |
| :--- | :--- |
| **RQ1 — Interface Language** | **Output length governs episode energy, not prompt length.** Chinese matched English prompt length (`1.01×`) yet consumed **+20% GPU energy** (`p_Holm = 0.007`) via `+18%` generated tokens, whereas Arabic stayed within `+4%` energy (`p_Holm = 0.493`) despite `+24%` longer prompts. |
| **RQ2 — Reasoning & Deployment** | **Explicit reasoning scales GPU energy by `1.41×–3.49×`** across all six models (all `p_Holm ≤ 0.045`) via longer generation time rather than higher power draw (`≤ 3.2%` power shift). Bounded reasoning also lifted Qwen3.5 4B Collaborative Cooking completion from `12/18` to `18/18` at comparable energy (`0.89×`). |
| **RQ2 — Model Size & Family** | **Smaller models are not automatically greener.** Repetitive loops caused Qwen3.5 4B (CC off) to spend **370.6 Wh** vs. **178.6 Wh** for Qwen3.5 27B. Quantized + MTP-4 Gemma 4 deployment profiles used **4.01×–6.86× (75–85%) less energy** than size-matched Qwen3.5 setups. |
| **RQ3 — Energy & Cooperation** | **More energy does not reliably improve cooperation.** Enabling reasoning produced zero Holm-significant gains in PD or CC outcomes. Pooling heterogeneous models in PD induces **Simpson's paradox** (pooled Spearman `ρ = −0.35` vs. within-cell median `ρ = −0.002`). |

---

## Repository Structure

```text
energy_efficiency_and_cooperation/
├── experiment.yaml            # Full pinned study config (model SHAs, seeds, serving flags, prompt hashes)
├── job.sbatch                 # Single-GPU Slurm batch wrapper with NVML energy telemetry
├── environment.yml            # Conda environment for statistical analysis, figures & CPU tests
├── requirements.txt           # Pinned runtime dependencies (Melting Pot fork, CodeCarbon, EcoLogits, NVML)
│
├── experiment/                # Cleanly modularized experiment runner
│   ├── run.py                 #   Factorial allocation planner, Slurm batch runner & evidence aggregator
│   ├── controller.py          #   Local vLLM async HTTP client with lossless request/seed logging
│   ├── hm.py                  #   Melting Pot dm_env scenario adapter & cooperation evaluator
│   ├── language.py            #   Compile-time AST prompt localization & protocol validator
│   └── measure.py             #   1 Hz NVML GPU energy counter, phase sync, CodeCarbon & EcoLogits wrapper
│
├── translations/              # Frozen prompt corpora (74 templates × 6 languages, SHA-256 verified)
│   ├── ar.json, en.json, es.json, fr.json, nl.json, zh.json
│   └── SHA256SUMS.txt         #   Exact digest manifest matching Appendix Table 4
│
├── data/                      # Complete measured dataset & statistical outputs
│   ├── episodes.csv           #   432 final episodes (421 complete + 11 retained model failures)
│   ├── attempts.csv           #   3 superseded infrastructure-error first attempts (audit log)
│   └── results/               #   OLS (HC3 + Holm), Wilcoxon, and sensitivity CSV tables + extras.json
│
├── analysis/                  # Reproducible statistics & publication figure pipeline
│   ├── build_table.py         #   Aggregates raw collection runs into data/episodes.csv & attempts.csv
│   ├── analyze.py             #   Primary matched-set OLS (HC3 + Holm), Wilcoxon & sensitivity checks
│   ├── diagnostics.py         #   Self-contained residual normality & heteroscedasticity checks
│   ├── tactile_engine.py      #   ACL two-column typography, L-axes & vector styling helpers
│   └── make_figures.py        #   Generates all 8 paper figures (Figs. 1–4 + Appendix Figs. 5–8)
│
├── assets/                    # Static visual assets for README & standalone figure rendering
│   ├── pipeline_overview.png  #   Figure 2 banner displayed above
│   ├── frames/{pd,cc}/        #   Native Melting Pot frames (t = 0, 20, 100, 200)
│   └── specimens/             #   Conceptual diagram specimens used in Figures 1 & 2
│
└── tests/
    └── test_core.py           # Fast CPU verification suite (prompt hashes, seeds, dataset, stats)
```

---

## Quickstart: Reproduce All Statistics & Figures

Reproducing all statistical tables, diagnostic checks, and all 8 ACL publication figures requires **no GPU** and takes under 30 seconds.

### 1. Create the environment

```bash
conda env create -f environment.yml
conda activate energy-cooperation
```

### 2. Verify frozen prompt corpus hashes

```bash
(cd translations && sha256sum -c SHA256SUMS.txt)
```

### 3. Recompute all statistical tables (RQ1–RQ3 & sensitivity checks)

```bash
python analysis/analyze.py
python analysis/diagnostics.py
```

Outputs are written to `data/results/` (`rq1_language.csv`, `rq2_thinking.csv`, `rq3_thinking_effect.csv`, `rq3_energy_association.csv`, `sensitivity.csv`, `extras.json`, and `diagnostics/`).

### 4. Render all 8 publication figures (PDF + 600-DPI PNG)

```bash
python analysis/make_figures.py
```

Outputs are written to `figures/` (and `assets/pipeline_overview.png` is synced to Figure 2):
- **Main paper (Figs. 1–4):** `fig_v2_intro_problem`, `fig_v2_system`, `fig_v2_ratios_simpson`, `fig_v2_heuristics`
- **Appendix (Figs. 5–8):** `fig_v2_app_rq1_by_model`, `fig_v2_app_paired_rq2`, `fig_v2_isoenergy`, `fig_v2_outcomes`

### 5. Run the CPU test suite

```bash
python -m pytest -q
```

---

## Running New GPU Episodes (Optional)

To execute new measured episodes on a Slurm GPU node (single NVIDIA RTX A6000 48 GB, vLLM `v0.33.0` Apptainer container):

1. Initialize the pinned upstream Hypothetical Minds submodule (`e1788c051608099f4b89c63d19de889a3706e36b`):
   ```bash
   git submodule update --init --recursive
   ```
2. Install runtime dependencies (`pip install -r requirements.txt`) and pull the pinned vLLM container digest documented in `experiment.yaml`.
3. Freeze an allocation plan for a pinned model key (e.g., `qwen3.5-9b` or `gemma4-12b`):
   ```bash
   python experiment/run.py plan outputs/pilot-run --stage pilot --model qwen3.5-9b --episodes-per-job 12
   ```
4. Submit each frozen task via `job.sbatch`:
   ```bash
   sbatch --time=<wall_minutes> job.sbatch outputs/pilot-run 0
   ```

---

## Frozen Prompt Corpora Provenance

Every episode across all six models uses the identical frozen prompt JSONs in `translations/` (74 templates extracted from Hypothetical Minds). Non-English templates were machine-translated once prior to collection and verified by `experiment/language.py` to preserve all dynamic placeholders (`⟦n⟧`), numeric literals, and quoted protocol identifiers (`action_plan`, coordinate functions, and dictionary keys). Only English received human review.

| Language | File | Templates | Reviewed | SHA-256 (first 16 hex) |
| :--- | :--- | :---: | :---: | :--- |
| English (`en`) | `translations/en.json` | 74 | Yes | `e9dbd62377a88948` |
| Arabic (`ar`) | `translations/ar.json` | 74 | No | `c35099df29c2cff6` |
| Spanish (`es`) | `translations/es.json` | 74 | No | `926a2f39c245b277` |
| French (`fr`) | `translations/fr.json` | 74 | No | `934f7014e4dde1cb` |
| Dutch (`nl`) | `translations/nl.json` | 74 | No | `0f312994755c0790` |
| Chinese (`zh`) | `translations/zh.json` | 74 | No | `43bea989f69d739c` |

---

## License & Citation

This repository is released under the [MIT License](LICENSE). Upstream Hypothetical Minds prompt templates follow the MIT License of [locross93/Hypothetical-Minds](https://github.com/locross93/Hypothetical-Minds).

```bibtex
@inproceedings{anonymous2026energy,
  title     = {Energy Efficiency and Cooperation in Interactive Multilingual LLM Agents},
  author    = {Anonymous Authors},
  year      = {2026}
}
```
