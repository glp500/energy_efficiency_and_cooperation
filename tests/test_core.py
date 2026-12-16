"""Focused CPU verification suite for configuration, prompt corpora, dataset, and analysis.

Runs without a GPU or network access:
    python -m pytest -q
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import analyze
from experiment import controller, language, run

ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Frozen Multilingual Prompt Corpora Integrity
# =============================================================================

def test_frozen_prompt_corpora_match_sha256_pins():
    """All six frozen prompt JSONs must match experiment.yaml SHA-256 hashes bit-for-bit."""
    config = run.configuration("qwen3.5-9b")
    pins = config["translations_sha256"]
    assert set(pins) == {"ar", "en", "es", "fr", "nl", "zh"}

    en_corpus = json.loads((ROOT / "translations/en.json").read_text())
    assert len(en_corpus["texts"]) == 74
    assert en_corpus["reviewed"] is True

    for lang, expected_hash in pins.items():
        path = ROOT / "translations" / f"{lang}.json"
        assert path.is_file(), f"Missing frozen corpus: {path}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected_hash, f"SHA-256 mismatch for {lang}.json"

        corpus = json.loads(path.read_text())
        assert set(corpus["texts"]) == set(en_corpus["texts"])
        for key, en_text in en_corpus["texts"].items():
            language.validate(en_text, corpus["texts"][key])


# =============================================================================
# 2. Study Configuration & Factorial Allocation Invariants
# =============================================================================

def test_all_six_models_allocate_72_common_random_number_episodes():
    """Each of the six models produces 72 factorial episodes sharing seeds within blocks."""
    models = ["qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"]
    for model_key in models:
        cfg = run.configuration(model_key)
        alloc = run.allocation(cfg, "collection", episode_minutes=45, episodes_per_job=12)
        episodes = alloc["episodes"]
        assert len(episodes) == 72
        assert alloc["context_tokens" if "context_tokens" in alloc else "episode_minutes"] == 45

        # Every cell inside a (game x replicate) block shares environment and sampling seeds.
        by_block = {}
        for ep in episodes:
            key = (ep["game"], ep["replicate"])
            by_block.setdefault(key, set()).add((ep["environment_seed"], ep["sampling_seed"]))
        assert len(by_block) == 6
        assert all(len(seeds) == 1 for seeds in by_block.values())


# =============================================================================
# 3. Controller Serialization & Sampling Validation
# =============================================================================

def test_controller_lossless_serialization_and_sampling_validation(tmp_path):
    """Non-JSON Python literals survive logging cleanly; invalid sampling raises ValueError."""
    payload = {"set_val": {3, 1, 2}, "ellipsis": Ellipsis, "bytes": b"ok"}
    target = tmp_path / "manifest.json"
    controller.save(target, payload)
    loaded = json.loads(target.read_text())
    assert loaded == {
        "set_val": {"python_set": [1, 2, 3]},
        "ellipsis": {"python_literal": "Ellipsis"},
        "bytes": {"bytes_hex": "6f6b"},
    }

    bad_sampling = {"temperature": -1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    try:
        controller.sampling_parameters(bad_sampling)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative temperature must be rejected")


# =============================================================================
# 4. Published 432-Episode Dataset & Statistical Reproduction Checks
# =============================================================================

def test_dataset_completeness_and_headline_findings():
    """Verify the 432-episode table and core RQ1–RQ3 estimates match the manuscript."""
    d = analyze.load()
    assert len(d) == 432
    assert (d["status"] == "complete").sum() == 421
    assert (d["status"] != "complete").sum() == 11
    assert set(d.loc[d["status"] != "complete", "model_key"]) == {"qwen3.5-4b"}
    assert np.isclose(d["gpu_energy_kwh"].sum(), 75.97, atol=0.02)

    c = d[d["status"] == "complete"].copy()
    lang, _ = analyze.rq1(c)
    zh_energy = lang[(lang["outcome"] == "GPU energy") & (lang["contrast"] == "zh")].iloc[0]
    assert np.isclose(zh_energy["ratio"], 1.20, atol=0.01)
    assert zh_energy["p_holm"] < 0.01

    _, assoc, _ = analyze.rq3(c)
    pd_coop = assoc[(assoc["game"] == "pd") & (assoc["outcome"] == "pd_cooperation_share")].iloc[0]
    assert pd_coop["spearman_pooled"] < -0.30
    assert abs(pd_coop["spearman_within_cell_median"]) < 0.05
