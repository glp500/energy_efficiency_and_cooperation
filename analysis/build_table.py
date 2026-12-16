"""Aggregate raw per-model collection allocations into the combined 432-episode dataset.

Usage:
    python analysis/build_table.py

Reads raw run directories under ``outputs/v2-collection-<model>`` (preferring ``-r1``
continuations when present) and writes:
  - ``data/episodes.csv`` — 432 final planned episodes (421 complete + 11 model failures)
  - ``data/attempts.csv`` — 3 superseded infrastructure-error attempts (excluded from outcomes)
"""

import json
import re
from pathlib import Path

import pandas as pd

# =============================================================================
# 1. Paths & Model Metadata
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent
RAW_OUT = ROOT / "outputs"
DEST = ROOT / "data"

MODELS = {
    # model_key: (family, size_tier, weight_precision)
    "qwen3.5-4b": ("Qwen3.5", "small", "bf16"),
    "qwen3.5-9b": ("Qwen3.5", "medium", "bf16"),
    "qwen3.5-27b": ("Qwen3.5", "large", "fp8"),
    "gemma4-e4b": ("Gemma 4", "small", "int4-qat"),
    "gemma4-12b": ("Gemma 4", "medium", "int4-qat"),
    "gemma4-31b": ("Gemma 4", "large", "int4-qat"),
}

COUNTER_RE = re.compile(r"^vllm:spec_decode_num_(draft|accepted)_tokens_total\{[^}]*\} ([0-9.e+]+)$")


# =============================================================================
# 2. Task & Speculative-Decoding Telemetry Parsers
# =============================================================================

def parse_spec_counters(lines):
    """Extract cumulative draft and accepted speculative token counts from Prometheus lines."""
    values = {}
    for line in lines or []:
        match = COUNTER_RE.match(line)
        if match:
            values[match.group(1)] = float(match.group(2))
    return values


def load_task_records(folder):
    """Map episode ID -> GPU node host, runtime seconds, and speculative-decoding deltas."""
    plan = json.loads((folder / "plan.json").read_text())
    records = {}
    for path in sorted(folder.glob("tasks/[0-9][0-9][0-9][0-9].json")):
        state = json.loads(path.read_text())
        before = parse_spec_counters(state.get("spec_decode_counters_at_start"))
        order = plan["tasks"][int(path.stem)]
        entries = sorted(
            state.get("completed_episodes", []) + state.get("failed_episodes", []),
            key=lambda e: order.index(e["index"]),
        )
        for entry in entries:
            after = parse_spec_counters(entry.get("spec_decode_counters"))
            delta = {k: after[k] - before[k] for k in ("draft", "accepted") if k in after and k in before}
            records[plan["episodes"][entry["index"]]["id"]] = {
                "host": state.get("host"),
                "episode_seconds": entry.get("seconds"),
                "spec_draft_tokens": delta.get("draft"),
                "spec_accepted_tokens": delta.get("accepted"),
            }
            before = after or before
    return records


# =============================================================================
# 3. Combined Dataset Builder
# =============================================================================

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows, attempts = [], []

    for key, (family, tier, precision) in MODELS.items():
        base = RAW_OUT / f"v2-collection-{key}"
        rerun = RAW_OUT / f"v2-collection-{key}-r1"
        final = rerun if rerun.exists() else base
        table = pd.read_csv(final / "episodes.csv")
        assert len(table) == 72 and table["id"].is_unique, key

        sources = {}
        for _, row in table.iterrows():
            folder = (final / row["data_allocation"]).resolve()
            sources.setdefault(folder, load_task_records(folder))
            summary = json.loads((folder / row["id"] / "summary.json").read_text())
            rows.append({
                **row.to_dict(),
                "model_key": key,
                "family": family,
                "size_tier": tier,
                "precision": precision,
                "source_allocation": folder.name,
                "rerun": folder.name.endswith("-r1"),
                "failure_kind": summary.get("failure_kind"),
                **sources[folder][row["id"]],
            })

        if rerun.exists():
            superseded = json.loads((rerun / "plan.json").read_text()).get("excluded_prior_episode_attempts", [])
            first = pd.read_csv(base / "episodes.csv").set_index("id")
            base_records = load_task_records(base)
            for ep_id in superseded:
                summary = json.loads((base / ep_id / "summary.json").read_text())
                attempts.append({
                    **first.loc[ep_id].to_dict(),
                    "id": ep_id,
                    "model_key": key,
                    "failure_kind": summary.get("failure_kind"),
                    "superseded_by": rerun.name,
                    **base_records.get(ep_id, {}),
                })

    episodes = pd.DataFrame(rows)
    episodes["block"] = episodes["game"] + "-r" + episodes["replicate"].astype(str)
    episodes["active_seconds"] = episodes["request_wall_seconds_sum"]
    episodes["prompt_tokens_per_request"] = episodes["prompt_tokens"] / episodes["requests"]
    episodes["spec_acceptance"] = episodes["spec_accepted_tokens"] / episodes["spec_draft_tokens"]

    assert len(episodes) == 432 and not episodes.duplicated(["model_key", "id"]).any()
    assert episodes.groupby(["model_key", "game", "language", "thinking"]).size().eq(3).all()

    episodes.to_csv(DEST / "episodes.csv", index=False)
    pd.DataFrame(attempts).to_csv(DEST / "attempts.csv", index=False)
    print(
        f"episodes.csv: {len(episodes)} rows ({episodes['status'].value_counts().to_dict()}); "
        f"attempts.csv: {len(attempts)} superseded attempts; hosts {sorted(episodes['host'].dropna().unique())}"
    )


if __name__ == "__main__":
    main()
