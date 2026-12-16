"""Plan a bounded allocation, run pinned Hypothetical Minds, or summarize saved evidence."""

import argparse
import ast
import asyncio
import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import yaml

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import language
from controller import REQUEST_TIMEOUT_SECONDS, Controller, sampling_parameters, save

# =============================================================================
# 1. Paths, Retry Controller & Signal Handling
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent


class EmptyFinalAnswer(ValueError):
    """An inference request and its retry both returned no final answer."""


class GameplayController(Controller):
    """Retry an empty answer once through the normal seeded, budgeted request path."""

    async def complete(self, system, user, temperature=None, json_output=False):
        for attempt in range(2):
            try:
                return await super().complete(system, user, temperature, json_output)
            except ValueError as error:
                # Match the pinned controller's already logged empty-answer failure.
                if json_output or error.args != ("Server returned no final answer",):
                    raise
                if attempt:
                    raise EmptyFinalAnswer("Server returned no final answer on either attempt") from error


def raise_on_term():
    """Turn TERM (per-episode timeout, Slurm wall, scancel) into SystemExit so except/finally
    blocks record the error, stop the server and save task state instead of dying silently."""
    def handler(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)


# =============================================================================
# 2. Configuration & Factorial Allocation Planning
# =============================================================================

def configuration(model=None):
    """One human-readable study configuration, materialized for one declared model.

    The frozen plan stores only the selected model's checkpoint, revision, weights format,
    sampling and complete server command, so editing another model's entry never changes
    this allocation's recorded configuration. No KG or historical controller is loaded.
    """
    config = yaml.safe_load((ROOT / "experiment.yaml").read_text())
    budget = ROOT / ".budget.yaml"
    # A private SBU balance applies only when sbu_per_gpu_hour is configured.
    if budget.exists() and config.get("sbu_per_gpu_hour") is not None:
        values = yaml.safe_load(budget.read_text())
        if set(values) != {"balance_sbu", "reserve_sbu"}:
            raise ValueError("Private .budget.yaml must contain balance_sbu and reserve_sbu only")
        config.update(values)
    models = config.pop("models", None)
    if models is not None:
        if model not in models:
            raise ValueError(f"Choose --model from {sorted(models)}")
        entry = models[model]
        config.update(model_key=model, model=entry["model"], model_revision=entry["revision"],
                      weights=entry["weights"], sampling=entry["sampling"])
        config["server_command"] = [*config["server_command"], "--model", entry["model"],
                                    "--revision", entry["revision"], *entry["server_args"]]
    return config


def context_limit(config):
    """Read the explicit serving capacity; every pinned model's native context is 262144 tokens."""
    command = config["server_command"]
    try:
        if command.count("--max-model-len") != 1:
            raise ValueError("Declare exactly one context limit")
        tokens = int(command[command.index("--max-model-len") + 1])
    except (ValueError, IndexError) as error:
        raise ValueError("Use one explicit integer --max-model-len") from error
    if not config["request_tokens"] < tokens <= 262144:
        raise ValueError("Context must exceed the reply allowance and stay within the pinned model's native 262144 tokens")
    return tokens


def allocation(config, stage, episode_minutes, episodes_per_job=None):
    """Allocate complete randomized language/mode blocks before any GPU request.

    Every cell of a game x replicate block shares one environment seed and one sampling-seed
    base (common random numbers): language, thinking and model contrasts inside a block start
    from the same native state, while replicates differ. ``episodes_per_job`` splits each
    randomized block, in order, into jobs that fit the cluster window. A null ``balance_sbu``
    (no SBU ledger) disables the budget check; GPU-hour ceilings are always reported.
    """
    if stage not in {"pilot", "collection", "diagnostic"} or not math.isfinite(episode_minutes) or episode_minutes <= 0:
        raise ValueError("Choose a valid stage and positive finite episode minutes")
    if episodes_per_job is not None and (type(episodes_per_job) is not int or episodes_per_job < 1):
        raise ValueError("episodes_per_job must be a positive integer")
    if episode_minutes != int(episode_minutes):
        raise ValueError("Use whole episode minutes: Slurm walls are whole minutes and batch checks them exactly")
    budgeted = config["balance_sbu"] is not None
    required = ["startup_minutes"]
    if budgeted:
        required += ["balance_sbu", "sbu_per_gpu_hour", "reserve_sbu", "pilot_minutes"]
    elif stage == "pilot" and episodes_per_job is None:
        required.append("pilot_minutes")
    for field in required:
        if not isinstance(config[field], (int, float)) or not math.isfinite(config[field]) or config[field] <= 0:
            raise ValueError(f"{field} must be positive and finite")
    if len(config["languages"]) != 6 or set(config["languages"]) != set(language.LANGUAGES):
        raise ValueError("Keep all six declared language conditions")
    # v2 keeps the two cooperation games (Cooking, PD); any declared subset must be unique and HM-supported.
    if not config["games"] or len(set(config["games"])) != len(config["games"]) or set(config["games"]) - set(language.GAMES):
        raise ValueError("Declare unique HM-supported games")
    if config["thinking"] != [False, True] or not isinstance(config["replicates"], int) or config["replicates"] < 1:
        raise ValueError("Declare both thinking modes and positive independent replication")
    if not isinstance(config["frames"], int) or not 1 <= config["frames"] <= 1500:
        raise ValueError("Use a horizon of 1–1500 native frames")
    if type(config["request_tokens"]) is not int or config["request_tokens"] < 1:
        raise ValueError("request_tokens must be a positive integer")
    thinking_budget = config.get("thinking_token_budget")
    if thinking_budget is not None and (
        type(thinking_budget) is not int or not 0 < thinking_budget < config["request_tokens"]
    ):
        raise ValueError("thinking_token_budget must be a positive integer below request_tokens")
    sampling_parameters(config.get("sampling"))
    rng, episodes, tasks = random.Random(config["seed"]), [], []
    conditions = [(lang, mode) for lang in config["languages"] for mode in config["thinking"]]
    replicate_count = {"diagnostic": 0, "pilot": 1, "collection": config["replicates"]}[stage]
    for replicate in range(replicate_count):
        games = list(config["games"])
        rng.shuffle(games)
        for game in games:
            cells = [("en", mode) for mode in config["thinking"]] if stage == "pilot" else conditions.copy()
            # Non-English pilot cells use the first declared game (v1: Cooking), so a subset keeps them.
            if stage == "pilot" and game == config["games"][0]:
                cells += [(lang, mode) for lang, mode in conditions if lang != "en"]
            rng.shuffle(cells)
            # Independent of shuffle order and model; 1000 apart so per-call seeds never overlap.
            block = replicate * len(config["games"]) + config["games"].index(game)
            task = []
            for lang, mode in cells:
                index = len(episodes)
                task.append(index)
                episodes.append(
                    {
                        "id": f"episode-{index:04d}",
                        "game": game,
                        "language": lang,
                        "thinking": mode,
                        "scenario": config["scenario"],
                        "replicate": replicate,
                        "frames": (200 if lang == "en" else 100) if stage == "pilot" else config["frames"],
                        "environment_seed": config["seed"] + 100000 + block,
                        "sampling_seed": config["seed"] + 200000 + 1000 * block,
                    }
                )
            tasks.append(task)
    if stage == "diagnostic":
        # Three serial requests with REQUEST_TIMEOUT_SECONDS each, plus two minutes to flush evidence.
        tasks, walls = [[]], [config["startup_minutes"] + math.ceil(3 * REQUEST_TIMEOUT_SECONDS / 60) + 2]
    else:
        if stage == "pilot":
            tasks = [[index for task in tasks for index in task]]
        if episodes_per_job is not None:
            tasks = [task[i:i + episodes_per_job] for task in tasks for i in range(0, len(task), episodes_per_job)]
        if stage == "pilot" and episodes_per_job is None:
            walls = [config["pilot_minutes"]]
        else:
            walls = [config["startup_minutes"] + len(task) * episode_minutes for task in tasks]
    window = (config.get("cluster") or {}).get("max_job_minutes")
    if window is not None and max(walls) > window:
        raise ValueError(f"A job wall exceeds the cluster's {window}-minute off-peak window; lower --episodes-per-job")
    gpu_hours = sum(walls) / 60
    maximum = committed = None
    if budgeted:
        maximum = gpu_hours * config["sbu_per_gpu_hour"]
        committed = config["pilot_minutes"] / 60 * config["sbu_per_gpu_hour"] if stage == "collection" else 0
        if maximum + committed + config["reserve_sbu"] > config["balance_sbu"]:
            raise ValueError("Allocation exceeds the budget after the pilot ceiling and reserve")
    return {
        "study": config["study"],
        "stage": stage,
        "config": config,
        "episodes": episodes,
        "tasks": tasks,
        "task_wall_minutes": walls,
        "episode_minutes": episode_minutes,
        "episodes_per_job": episodes_per_job,
        "maximum_gpu_hours": gpu_hours,
        "maximum_gpu_sbu": maximum,
        "pilot_ceiling_accounted_sbu": committed,
        "reserve_sbu": config["reserve_sbu"],
        "runtime_forecast": False,
        "confirmatory": False,
    }


def source_hashes():
    """Freeze execution glue, selected upstream code and configuration independently of Git's index."""
    paths = [
        *(ROOT / "experiment").glob("*.py"),
        ROOT / "experiment.yaml",
        ROOT / "environment.yml",
        ROOT / "requirements.txt",
        *sorted((ROOT / "translations").glob("*.json")),
        *language.sources(),
        language.UPSTREAM / "llm_plan/env/mp_llm_env.py",
        language.UPSTREAM / "llm_plan/agent/action_funcs.py",
        language.UPSTREAM / "utils.py",
        *sorted((language.UPSTREAM / "llm_plan/sprite_labels").rglob("*.png")),
    ]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def diagnostic_cases(config, paths):
    """Freeze three English thinking-on RWS/PD failures, preserving the established RWS correction."""
    if not paths or len(paths) != 3 or len({p.resolve() for p in paths}) != 3:
        raise ValueError("Diagnostic requires --replay with three distinct saved requests.jsonl files")
    cases = []
    for path in paths:
        data = path.read_bytes()
        previous = json.loads((path.parents[1] / "plan.json").read_text())["config"]
        if any(previous[key] != config[key] for key in ("model", "model_revision", "hm_revision", "meltingpot_revision")):
            raise ValueError("Replay model or implementation pin differs from the current allocation")
        spec = json.loads((path.parent / "summary.json").read_text())
        if spec["game"] not in {"rws", "pd"} or spec["language"] != "en" or spec["thinking"] is not True:
            raise ValueError("This diagnostic accepts English thinking-on RWS/PD failures only")
        failed = [r for r in map(json.loads, data.decode().splitlines())
                  if r.get("response", {}).get("choices", [{}])[0].get("finish_reason") == "length"]
        if not failed:
            raise ValueError("Replay source has no saved length-limited response")
        request = failed[-1]
        if request["model"] != config["model"] or request["thinking"] is not True or type(request["sampling_seed"]) is not int:
            raise ValueError("Replay request model, thinking mode or seed is inconsistent")
        if [m["role"] for m in request["messages"]] != ["system", "user"]:
            raise ValueError("Replay needs the original system/user message pair")
        prompt = request["messages"][1]["content"]
        key = "action_plan" if "'action_plan'" in prompt else "possible_opponent_inventory"
        if key not in prompt:
            raise ValueError("Replay prompt lacks the expected dictionary key")
        system = request["messages"][0]["content"]
        if spec["game"] == "rws" and "rws_payoff_normalization" not in spec.get("prompt_corrections", []):
            system = language.correct_payoff(system)
        cases.append({"source": str(path.resolve()), "source_sha256": hashlib.sha256(data).hexdigest(),
                      "game": spec["game"], "request": request, "expected_key": key, "replay_system": system})
    if sorted(case["game"] for case in cases) != ["pd", "rws", "rws"]:
        raise ValueError("Transition diagnostic requires two RWS failures and one PD failure")
    return cases


def check_translations(directory, config):
    """Validate a complete corpus; with pins, refuse any byte difference from the frozen corpus."""
    pins = config.get("translations_sha256")
    if pins is not None:
        found = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.glob("*.json")}
        if found != pins:
            raise ValueError("Translations differ from the pinned frozen corpus; pass --translations with it")
    for lang in config["languages"]:
        corpus = json.loads((directory / f"{lang}.json").read_text())
        for key, text in language.source_texts().items():
            language.validate(text, corpus["texts"][key])


# =============================================================================
# 3. Plan Freezing & Continuation Across Runs
# =============================================================================

def plan(output, stage, minutes, pilot=None, replays=None, model=None, episodes_per_job=None, translations=None):
    """Create a new self-contained plan; collection requires a completed pilot with the same sources."""
    config = configuration(model)
    value = allocation(config, stage, minutes, episodes_per_job)
    if stage == "diagnostic":
        try:
            command = config["server_command"]
            transition = json.loads(command[command.index("--reasoning-config") + 1])
        except (ValueError, IndexError, TypeError) as error:
            raise ValueError("Transition diagnostic requires a valid --reasoning-config") from error
        end = transition.get("reasoning_end_str") if isinstance(transition, dict) else None
        if not isinstance(end, str) or not end.endswith("</think>") or end == "</think>":
            raise ValueError("Transition diagnostic requires a phrase before </think>")
        value["reasoning_transition"] = transition
        value["replays"] = diagnostic_cases(config, replays)
        value["diagnostic_check"] = "reasoning_transition"
    elif replays:
        raise ValueError("--replay is only valid with --stage diagnostic")
    hashes = source_hashes()
    if stage == "collection":
        if pilot is None:
            raise ValueError("Collection requires --pilot pointing to the completed pilot allocation")
        previous = json.loads((pilot / "plan.json").read_text())
        budget = {"balance_sbu", "reserve_sbu"}
        if (previous["stage"] != "pilot" or previous["source_hashes"] != hashes
                or {k: v for k, v in previous["config"].items() if k not in budget}
                != {k: v for k, v in json.loads(json.dumps(config)).items() if k not in budget}):
            raise ValueError("Pilot and collection must use identical execution sources and model settings")
        import csv

        # Declared final model failures are outcomes, not pilot defects: they are listed for review
        # instead of forcing a rerun. Timeouts and infrastructure errors still block collection.
        final_kinds, pilot_failures = set(config.get("final_failure_kinds", [])), []
        for index in range(len(previous["tasks"])):
            completed = json.loads((pilot / "tasks" / f"{index:04d}.json").read_text())
            if completed["status"] not in {"complete", "complete_with_episode_failures"}:
                raise ValueError("The bounded end-to-end pilot has not completed")
            energy = pilot / "energy" / f"{index:04d}"
            measurement = json.loads((energy / "measurement-summary.json").read_text())
            if (
                measurement["status"] != "complete"
                or measurement["child_exit_code"] != 0
                or not (measurement["whole_sampler_window"].get("gpu_energy_kwh", 0) or 0) > 0
            ):
                raise ValueError("Pilot needs successful measured GPU energy")
            with (energy / "emissions.csv").open() as stream:
                carbon = list(csv.DictReader(stream))
            if len(carbon) != 1 or carbon[0]["codecarbon_version"] != "3.3.2" or float(carbon[0]["gpu_energy"]) <= 0:
                raise ValueError("Pilot needs the pinned CodeCarbon GPU measurement")
            impacts = json.loads((energy / "impacts-summary.json").read_text())
            if impacts["version"] != "0.11.3" or impacts["requests"] < 1:
                raise ValueError("Pilot needs EcoLogits request accounting, including unavailable statuses")
        for spec in previous["episodes"]:
            result = json.loads((pilot / spec["id"] / "summary.json").read_text())
            if result["status"] != "complete" and result.get("failure_kind") in final_kinds:
                pilot_failures.append({"id": spec["id"], "game": spec["game"], "language": spec["language"],
                                       "thinking": spec["thinking"], "failure_kind": result["failure_kind"]})
            elif result["status"] != "complete" or result["frames"] < 1:
                raise ValueError("Pilot has missing or failed gameplay")
        value["pilot_final_failures"] = pilot_failures
        source = pilot / "translations"
    else:
        source = ROOT / "translations" if translations is None else translations
    if stage == "collection" or config.get("translations_sha256") is not None:
        check_translations(source, config)
    elif translations is not None:
        raise ValueError("--translations requires translations_sha256 pins in experiment.yaml")
    value["source_hashes"] = hashes
    value["recovery_policy"] = dict(language.RECOVERY_POLICY)
    result = freeze_plan(output, value, source)
    if stage == "collection":
        result["pilot_final_failures"] = value["pilot_final_failures"]
    return result


def freeze_plan(output, value, translations):
    """Publish a fresh source/translation snapshot; never overwrite an attempted allocation."""
    value["context_tokens"] = context_limit(value["config"])
    value["hm_commit"] = subprocess.check_output(["git", "-C", str(language.UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if value["hm_commit"] != value["config"]["hm_revision"]:
        raise ValueError("HM checkout differs from the pinned revision")
    output.mkdir(parents=True, exist_ok=False)
    for name in value["source_hashes"]:
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copytree(translations, output / "translations")
    save(output / "plan.json", value)
    return {
        "episodes": len(value["episodes"]),
        **({"replay_requests": 3, "check": value["diagnostic_check"]} if value["stage"] == "diagnostic" else {}),
        "jobs": len(value["tasks"]),
        "maximum_gpu_hours": value.get("maximum_gpu_hours"),
        "maximum_gpu_sbu": value["maximum_gpu_sbu"],
        "task_wall_minutes": value["task_wall_minutes"],
    }


def retained_root(root, reference):
    """Resolve a portable sibling allocation reference, refusing changed/missing provenance."""
    origin = (root / reference["allocation"]).resolve()
    if hashlib.sha256((origin / "plan.json").read_bytes()).hexdigest() != reference["plan_sha256"]:
        raise ValueError("Retained allocation plan changed; preserve original provenance")
    return origin


def continue_collection(output, previous, episode_minutes=None, games=None):
    """Freeze incomplete episodes with an optional explicit deadline extension; retain every attempt.

    Only language.py, run.py, the serving-context setting and controller.py's plain serializer may differ.
    Other controller code must be AST-identical to its previous version. This is
    an explicit software revision, not identical-source collection or a new pilot;
    the current balance already includes earlier pilot/collection spending.
    A partial episode whose ``failure_kind`` is in the plan's declared ``final_failure_kinds``
    is retained as a final outcome and never rerun; other partial attempts are rerun.
    ``games`` limits the continuation to those games' tasks (v2 reruns PD timeouts while the
    Cooking tasks stay in, and are later submitted from, the original plan).
    """
    value = json.loads((previous / "plan.json").read_text())
    config, hashes = configuration(value["config"].get("model_key")), source_hashes()
    if value["stage"] != "collection":
        raise ValueError("Continue only an existing collection allocation")
    previous_minutes = value["episode_minutes"]
    minutes = previous_minutes if episode_minutes is None else episode_minutes
    if (not isinstance(minutes, (int, float)) or not math.isfinite(minutes)
            or minutes <= 0 or minutes < previous_minutes or minutes != int(minutes)):
        raise ValueError("Continuation episode minutes must be finite and cannot reduce the previous deadline")
    previous_context, context = context_limit(value["config"]), context_limit(config)
    if context < previous_context:
        raise ValueError("Continuation cannot reduce the serving context")
    comparison = {k: v for k, v in config.items() if k not in {"balance_sbu", "reserve_sbu"}}
    comparison["server_command"] = list(config["server_command"])
    comparison["server_command"][comparison["server_command"].index("--max-model-len") + 1] = (
        value["config"]["server_command"][value["config"]["server_command"].index("--max-model-len") + 1]
    )
    if comparison != {k: v for k, v in value["config"].items() if k not in {"balance_sbu", "reserve_sbu"}}:
        raise ValueError("Continuation cannot change the research design or model settings")
    old_hashes = value["source_hashes"]
    changed = {name for name in hashes.keys() | old_hashes.keys() if hashes.get(name) != old_hashes.get(name)}
    if changed - {"experiment/language.py", "experiment/run.py", "experiment/controller.py", "experiment.yaml"}:
        raise ValueError("Continuation permits only reviewed parsing, serialization and allocation/report changes")
    if "experiment/controller.py" in changed:
        trees = []
        for path in (previous / "source/experiment/controller.py", ROOT / "experiment/controller.py"):
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError as error:
                raise ValueError("Cannot verify the controller serializer change") from error
            tree.body = [node for node in tree.body if not (isinstance(node, ast.FunctionDef) and node.name == "plain")]
            trees.append(ast.dump(tree))
        if (trees[0] != trees[1]
                or hashlib.sha256((ROOT / "experiment/controller.py").read_bytes()).hexdigest() != hashes["experiment/controller.py"]):
            raise ValueError("Only the plain serializer may change; inference and request logging must remain identical")
    for name, digest in old_hashes.items():
        if hashlib.sha256((previous / "source" / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Previous source snapshot differs from its recorded hashes")
    states = [json.loads(path.read_text()) for path in previous.glob("tasks/[0-9][0-9][0-9][0-9].json")]
    recorded = {item["index"] for state in states for item in state["completed_episodes"]}
    recorded_failures = {item["index"] for state in states for item in state.get("failed_episodes", [])}
    final_kinds = set(value["config"].get("final_failure_kinds", []))
    finals = 0
    inherited, excluded = {}, list(value.get("excluded_prior_episode_attempts", []))
    for index, spec in enumerate(value["episodes"]):
        reference = value.get("episode_sources", {}).get(spec["id"])
        origin = retained_root(previous, reference) if reference else previous
        folder = origin / spec["id"]
        target = folder / "summary.json"
        if not target.exists():
            target = folder / "manifest.json"
        if not target.exists():
            if reference:
                raise ValueError("Retained completed episode is missing")
            continue
        summary = json.loads(target.read_text())
        complete = summary["status"] == "complete"
        final = not complete and summary.get("failure_kind") in final_kinds
        if not (complete or final):
            if reference:
                raise ValueError("Retained completed episode is no longer complete")
            if spec["id"] not in excluded:
                excluded.append(spec["id"])
            continue
        if (any(summary.get(k) != v for k, v in spec.items() if k != "frames")
                or (complete and not 0 < summary["frames"] <= spec["frames"])
                or (complete and summary["frames"] < spec["frames"] and summary.get("native_terminated") is not True)
                or (reference is None and index not in (recorded if complete else recorded_failures))):
            raise ValueError("Completed episode differs from its planned condition or task provenance")
        finals += final
        inherited[spec["id"]] = {
            "allocation": os.path.relpath(origin, output),
            "plan_sha256": hashlib.sha256((origin / "plan.json").read_bytes()).hexdigest(),
        }
    tasks = [[i for i in task if value["episodes"][i]["id"] not in inherited] for task in value["tasks"]]
    if games is not None:
        tasks = [task for task in tasks if {value["episodes"][i]["game"] for i in task} <= set(games)]
    tasks = [task for task in tasks if task]
    if not tasks:
        raise ValueError("Collection is already complete")
    walls = [config["startup_minutes"] + len(task) * minutes for task in tasks]
    window = (config.get("cluster") or {}).get("max_job_minutes")
    if window is not None and max(walls) > window:
        raise ValueError(f"A job wall exceeds the cluster's {window}-minute off-peak window")
    maximum = None
    if config["balance_sbu"] is not None or value["config"]["balance_sbu"] is not None:
        maximum = sum(walls) / 60 * config["sbu_per_gpu_hour"]
        if (any(not isinstance(config[k], (int, float)) or not math.isfinite(config[k]) or config[k] <= 0
                for k in ("balance_sbu", "reserve_sbu")) or maximum + config["reserve_sbu"] > config["balance_sbu"]):
            raise ValueError("Remaining allocation exceeds the refreshed budget and reserve")
    check_translations(previous / "translations", config)
    value.update(config=config, source_hashes=hashes, tasks=tasks, task_wall_minutes=walls,
                 recovery_policy=dict(language.RECOVERY_POLICY),
                 previous_context_tokens=previous_context,
                 episode_minutes=minutes, previous_episode_minutes=previous_minutes,
                 maximum_gpu_hours=sum(walls) / 60, maximum_gpu_sbu=maximum, pilot_ceiling_accounted_sbu=0, reserve_sbu=config["reserve_sbu"],
                 episode_sources=inherited, continued_from={"allocation": os.path.relpath(previous, output),
                 "plan_sha256": hashlib.sha256((previous / "plan.json").read_bytes()).hexdigest()},
                 reviewed_source_changes=sorted(changed), excluded_prior_episode_attempts=excluded,
                 continued_games=sorted(games) if games is not None else None)
    result = freeze_plan(output, value, previous / "translations")
    return {**result, "retained_complete": len(inherited) - finals, "retained_final_failures": finals,
            "remaining_episodes": sum(map(len, tasks)),
            "episode_minutes": minutes, "previous_episode_minutes": previous_minutes,
            "context_tokens": context, "previous_context_tokens": previous_context,
            "recovery_policy": value["recovery_policy"]}


# =============================================================================
# 4. Diagnostic Replay & Single-Episode Execution
# =============================================================================

async def replay(root):
    """Test the configured native reasoning transition once on each frozen failure; no study data or retries."""
    value = json.loads((root / "plan.json").read_text())
    config = value["config"]
    sys.path.insert(0, str(language.UPSTREAM))
    result = {"status": "partial", "study_data": False, "check": "reasoning_transition",
              "cases": [], "ready_for_pilot": False}
    target = root / "diagnostic-summary.json"
    save(target, result)
    for index, case in enumerate(value["replays"]):
        game, agent_file = language.GAMES[case["game"]]
        module = language.load_module("hm_replay_parser", language.UPSTREAM / "llm_plan/agent" / game / f"{agent_file}.py")
        actor = module.DecentralizedAgent({"agent_id": "player_0", "self_improve": True}, None)
        request = case["request"]
        output = root / "replays" / f"case-{index:02d}"
        output.mkdir(parents=True, exist_ok=False)
        controller = Controller(
            config["server_url"], config["model"], output, True, request["sampling_seed"],
            config["request_tokens"], 1, config.get("thinking_token_budget"), sampling=config.get("sampling"),
        )
        controller.extract_dict = actor.extract_dict
        row = {"case": index, "game": case["game"], "passed": False, "source_sha256": case["source_sha256"]}
        try:
            answer = await controller.complete(case["replay_system"], request["messages"][1]["content"])
            parsed = actor.extract_dict(answer)
            if not isinstance(parsed, dict) or case["expected_key"] not in parsed:
                raise ValueError(f"Missing required upstream dictionary key: {case['expected_key']}")
            row.update(passed=True, parsed=parsed)
        except (OSError, ValueError, RuntimeError) as error:
            row["error"] = repr(error)
        request_log = output / "requests.jsonl"
        if request_log.exists():
            row["request_status"] = json.loads(request_log.read_text())["status"]
        result["cases"].append(row)
        save(target, result)
    result.update(status="complete", passed=sum(row["passed"] for row in result["cases"]))
    result["ready_for_pilot"] = result["passed"] == 3
    save(target, result)
    return result


def episode(root, index):
    """Run HM's original agent and loop in a fresh process, with bounded frames and full evidence."""
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("COORDINATION_MEASUREMENTS"):
        raise ValueError("Run episodes through the measured allocation, not as an untracked command")
    raise_on_term()
    import numpy as np
    import tensorflow as tf
    from meltingpot.utils.substrates import builder

    import hm
    from measure import set_phase

    plan_data = json.loads((root / "plan.json").read_text())
    spec, config = plan_data["episodes"][index], plan_data["config"]
    if spec["id"] in plan_data.get("episode_sources", {}):
        raise ValueError("Episode is retained from a prior allocation; do not rerun completed data")
    output = root / spec["id"]
    output.mkdir(exist_ok=False)
    manifest = {
        **spec,
        "status": "partial",
        "model": config["model"],
        "model_key": config.get("model_key"),
        "model_revision": config.get("model_revision"),
        "weights": config.get("weights"),
        "hm_commit": config["hm_revision"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "monetary_inference_cost": None,
        "recovery_policy": plan_data.get("recovery_policy", dict(language.RECOVERY_POLICY)),
    }
    save(output / "manifest.json", manifest)
    env, actor = None, None
    try:
        tf.config.set_visible_devices([], "GPU")
        random.seed(spec["environment_seed"])
        np.random.seed(spec["environment_seed"])
        tf.random.set_seed(spec["environment_seed"])
        corpus = json.loads((root / "translations" / f"{spec['language']}.json").read_text())
        manifest["translation_reviewed"] = corpus["reviewed"]
        manifest["corpus_sha256"] = hashlib.sha256((root / "translations" / f"{spec['language']}.json").read_bytes()).hexdigest()
        sys.path.insert(0, str(language.UPSTREAM))
        game, agent_file = language.GAMES[spec["game"]]
        agent_module = language.load_module(
            "hm_agent", language.UPSTREAM / "llm_plan/agent" / game / f"{agent_file}.py", corpus["texts"]
        )
        runner = language.load_module("hm_episode", language.UPSTREAM / "environments" / f"{game}.py", corpus["texts"])
        perception = language.load_module("hm_perception", language.UPSTREAM / "llm_plan/env/mp_llm_env.py", perception=True)
        controller = GameplayController(
            config["server_url"],
            config["model"],
            output,
            spec["thinking"],
            spec["sampling_seed"],
            config["request_tokens"],
            config["request_limit"],
            thinking_token_budget=config.get("thinking_token_budget"),
            sampling=config.get("sampling"),
        )
        actor = agent_module.DecentralizedAgent({"agent_id": "player_0", "self_improve": True}, controller)
        controller.extract_dict = actor.extract_dict
        manifest["prompt_corrections"] = []
        if spec["game"] in {"rws", "arena"}:
            actor.system_message = language.correct_payoff(actor.system_message)
            manifest["prompt_corrections"].append("rws_payoff_normalization")
        actor.system_message += "\n" + corpus["response_instruction"]
        actor.agent_type, actor.llm_type = "hm", "gpt4"  # Select HM's generic parser, independent of server model name.
        hm.OUTPUT, hm.FRAME_LIMIT = output, spec["frames"]
        sprites = output / "sprites" / game
        shutil.copytree(language.UPSTREAM / "llm_plan/sprite_labels" / game, sprites)
        (sprites.parent / "unlabeled_patches").mkdir()
        set_phase("environment_setup", spec["id"])
        with patch.object(builder, "builder", partial(builder.builder, env_seed=spec["environment_seed"])):
            env = perception.MeltingPotLLMEnv(game, str(sprites), spec["scenario"])
        (output / "results").mkdir()
        os.chdir(output)
        set_phase("gameplay", spec["id"])
        with (
            (output / "console.log").open("w") as console,
            contextlib.redirect_stdout(console),
            contextlib.redirect_stderr(console),
        ):
            frames = asyncio.run(runner.run_episode(env, actor))
        manifest.update(
            status="complete",
            focal_return=env._env.returns[0],
            frame_folder=frames,
            requests=controller.calls,
            **env._env.summary(),
        )
    except BaseException as error:
        manifest["error"] = repr(error)
        manifest["failure_kind"] = (
            "plan_exhausted" if isinstance(error, language.PlanError)
            else "empty_final_answer" if isinstance(error, EmptyFinalAnswer)
            else "request_limit" if isinstance(error, RuntimeError)
            and error.args == ("Episode request limit reached; preserve this episode as failed",)
            else "episode_error"
        )
        raise
    finally:
        if env is not None:
            manifest.update(env._env.summary())
            env._env.close()
        if actor is not None:
            manifest["hypotheses"] = {key: value for key, value in actor.__dict__.items() if "hypothes" in key}
        save(output / "summary.json", manifest)
        save(output / "manifest.json", manifest)


# =============================================================================
# 5. Cluster Preflight & Slurm Batch Orchestration
# =============================================================================

def spec_decode_counters(config):
    """Raw cumulative vLLM speculative-decoding Prometheus lines; an unreachable server stays explicit."""
    try:
        with urllib.request.urlopen(config["server_url"].removesuffix("/v1") + "/metrics", timeout=5) as response:
            text = response.read()
        text = text.decode() if isinstance(text, bytes) else text
    except OSError as error:
        return {"error": repr(error)}
    return [line for line in text.splitlines() if line.startswith("vllm:spec_decode")]


def daytime_conflict(start, minutes, cluster):
    """Return the first weekday working-hours window overlapping [start, start + minutes], or None.

    ``start`` is timezone-aware. Windows are built in the cluster's zone and compared as
    absolute instants, so daylight-saving changes cannot shift the boundary. Public holidays
    are not modelled; they only make the check stricter than cluster policy requires.
    """
    zone = ZoneInfo(cluster["timezone"])
    opening, closing = (dt.time.fromisoformat(value) for value in cluster["daytime"])
    end = start + dt.timedelta(minutes=minutes)
    day = start.astimezone(zone).date()
    while (begin := dt.datetime.combine(day, opening, zone)) < end:
        finish = dt.datetime.combine(day, closing, zone)
        if day.weekday() < 5 and start < finish:
            return begin, finish
        day += dt.timedelta(days=1)
    return None


def preflight(root, index, now=None):
    """Check the board and off-peak window before measurement or task files exist.

    Returns None when the job may start, or the cluster-local time at which the same task can
    be resubmitted. A different GPU type raises: every episode must use the planned board.
    """
    value = json.loads((root / "plan.json").read_text())
    cluster = value["config"].get("cluster")
    if not cluster:
        return None
    name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if name != cluster["gpu_name"]:
        raise ValueError(f"Plan requires exactly one {cluster['gpu_name']}; allocated {name!r}")
    now = now or dt.datetime.now(dt.timezone.utc)
    conflict = daytime_conflict(now, value["task_wall_minutes"][index], cluster)
    return None if conflict is None else conflict[1].strftime("%Y-%m-%dT%H:%M:%S")


def batch(root, index):
    """Keep one server; isolate tagged model-plan failures and stop on timeouts/runtime faults."""
    from measure import set_phase

    raise_on_term()
    value = json.loads((root / "plan.json").read_text())
    config = value["config"]
    if value["source_hashes"] != source_hashes():
        raise ValueError("Execution sources changed; make a fresh allocation")
    if value.get("recovery_policy", language.RECOVERY_POLICY) != language.RECOVERY_POLICY:
        raise ValueError("Recovery policy differs from the frozen allocation")
    if not 0 <= index < len(value["tasks"]):
        raise ValueError("Task index outside allocation")
    installed = importlib.metadata.distribution("dm-meltingpot").read_text("direct_url.json")
    if not installed or json.loads(installed).get("vcs_info", {}).get("commit_id") != config["meltingpot_revision"]:
        raise ValueError("Install the pinned HM Melting Pot fork into the new Conda environment")
    # This is checked before starting a model process or issuing a request.
    allocated_seconds = int(os.environ.get("COORDINATION_ALLOCATED_SECONDS", "0"))
    if not os.environ.get("SLURM_JOB_ID") or allocated_seconds != int(value["task_wall_minutes"][index] * 60):
        raise ValueError("Use job.sbatch with exactly the frozen task wall time")
    (root / "tasks").mkdir(exist_ok=True)
    path = root / "tasks" / f"{index:04d}.json"
    if path.exists():
        raise ValueError("Task already attempted; preserve its outputs and allocate a new run")
    state = {
        "status": "partial",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(),
        "completed_episodes": [],
        "failed_episodes": [],
        "package_versions": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
    }
    save(path, state)
    server = None
    try:
        # A pre-existing server would be outside the measured child tree and frozen startup policy.
        try:
            urllib.request.urlopen(config["server_url"] + "/models", timeout=1).close()
        except OSError:
            pass
        else:
            raise RuntimeError("Port is occupied; stop the existing model server before this allocation")
        with (root / "tasks" / f"server-{index:04d}.log").open("w") as log:
            server = subprocess.Popen(config["server_command"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + config["startup_minutes"] * 60
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Model server exited; inspect the saved server log")
                try:
                    with urllib.request.urlopen(config["server_url"] + "/models", timeout=2) as response:
                        models = json.load(response)
                    if config["model"] not in {m["id"] for m in models["data"]}:
                        raise ValueError("Server exposed a different model")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Model startup exceeded its frozen allowance")
                    time.sleep(1)
            # The inference stack lives in the container's .venv, outside package_versions.
            try:
                with urllib.request.urlopen(config["server_url"].removesuffix("/v1") + "/version", timeout=2) as response:
                    state["vllm_version"] = json.load(response).get("version")
            except OSError as error:
                state["vllm_version"], state["vllm_version_error"] = None, repr(error)
            state["spec_decode_counters_at_start"] = spec_decode_counters(config)  # baseline for episode deltas
            save(path, state)
            if value["stage"] == "diagnostic":
                set_phase("generation_diagnostic", "replays")
                result = asyncio.run(replay(root))
                if not result["ready_for_pilot"]:
                    raise RuntimeError("Transition diagnostic failed; inspect diagnostic-summary.json before another allocation")
            # A pinned frozen corpus is complete; concurrent pilot jobs must not rewrite it.
            if value["stage"] == "pilot" and config.get("translations_sha256") is None:
                set_phase("translation_preparation", "preparation")
                output = root / "preparation"
                output.mkdir(exist_ok=False)
                translator = Controller(
                    config["server_url"], config["model"], output, False, config["seed"], config["request_tokens"], 100000,
                    sampling=config.get("sampling"),
                )
                asyncio.run(language.prepare(root / "translations", translator))
            for row in value["tasks"][index]:
                started = time.monotonic()
                try:
                    subprocess.run([
                        "apptainer", "exec", str(ROOT / config.get("container", "harvest.sif")), sys.executable,
                        str(ROOT / "experiment/run.py"), "episode", str(root), "--index", str(row),
                    ], cwd=ROOT, check=True, timeout=value["episode_minutes"] * 60)
                except subprocess.CalledProcessError:
                    target = root / value["episodes"][row]["id"] / "summary.json"
                    result = json.loads(target.read_text()) if target.exists() else {}
                    if (result.get("id") != value["episodes"][row]["id"] or result.get("status") != "partial"
                            or result.get("failure_kind") not in {"plan_exhausted", "request_limit", "empty_final_answer"}):
                        raise
                    entry = {"index": row, "seconds": time.monotonic() - started,
                             "error": result["error"], "failure_kind": result["failure_kind"]}
                    state["failed_episodes"].append(entry)
                else:
                    entry = {"index": row, "seconds": time.monotonic() - started}
                    state["completed_episodes"].append(entry)
                # Cumulative server counters after each episode; differences give per-episode draft acceptance.
                entry["spec_decode_counters"] = spec_decode_counters(config)
                save(path, state)
                set_phase("between_episodes", value["episodes"][row]["id"])
            state["status"] = "complete_with_episode_failures" if state["failed_episodes"] else "complete"
    except BaseException as error:
        state["error"] = repr(error)
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        save(path, state)


# =============================================================================
# 6. Evidence Aggregation & CLI Entrypoint
# =============================================================================

def report(root):
    """Read saved outputs only; failures and missing measurements remain explicit."""
    import csv

    rows = []
    allocation_data = json.loads((root / "plan.json").read_text())
    task_errors = {}
    task_statuses = {}
    for path in sorted(root.glob("tasks/[0-9][0-9][0-9][0-9].json")):
        state = json.loads(path.read_text())
        task_statuses[path.stem] = state["status"]
        if state.get("error"):
            task_errors[path.stem] = state["error"]
    if allocation_data["stage"] == "diagnostic":
        target = root / "diagnostic-summary.json"
        result = json.loads(target.read_text()) if target.exists() else {
            "status": "failed" if task_errors else "not_started", "ready_for_pilot": False,
        }
        return {**result, "task_errors": task_errors}
    origins = {spec["id"]: retained_root(root, allocation_data["episode_sources"][spec["id"]])
               if spec["id"] in allocation_data.get("episode_sources", {}) else root
               for spec in allocation_data["episodes"]}
    phases = {origin: [phase for path in sorted(origin.glob("energy/*/measurement-summary.json"))
                      for phase in json.loads(path.read_text())["phases"]] for origin in set(origins.values())}
    for spec in allocation_data["episodes"]:
        folder = origins[spec["id"]] / spec["id"]
        path, manifest = folder / "summary.json", folder / "manifest.json"
        value = (
            json.loads(path.read_text())
            if path.exists()
            else json.loads(manifest.read_text())
            if manifest.exists()
            else {**spec, "status": "not_started"}
        )
        requests = folder / "requests.jsonl"
        calls = [json.loads(line) for line in requests.read_text().splitlines()] if requests.exists() else []
        row = {
            key: value.get(key)
            for key in (
                "id",
                "model",
                "game",
                "language",
                "thinking",
                "replicate",
                "status",
                "error",
                "frames",
                "focal_return",
                "collective_return",
                "per_capita_return",
                "pd_interactions",
                "pd_cooperation_share",
                "pd_partner_cooperation_share",
                "translation_reviewed",
            )
        }
        row["data_allocation"] = os.path.relpath(origins[spec["id"]], root)
        for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens_reported"):
            counts = [call.get(field) for call in calls]
            row[field] = sum(counts) if counts and all(count is not None for count in counts) else None
        row["requests"] = len(calls)
        row["failed_requests"] = sum(call["status"] not in {"complete", "truncated_after_dictionary"} for call in calls)
        row["truncated_after_dictionary_requests"] = sum(call["status"] == "truncated_after_dictionary" for call in calls)
        row["truncated_without_dictionary_requests"] = sum(call["status"] == "truncated_without_dictionary" for call in calls)
        row["request_wall_seconds_sum"] = sum(
            call["backend_batch_end_monotonic"] - call["backend_batch_start_monotonic"] for call in calls
        )
        measured = [
            phase
            for phase in phases[origins[spec["id"]]]
            if phase.get("episode_id") == spec["id"] and phase["phase"] in {"environment_setup", "gameplay"}
        ]
        energy = [phase["gpu_energy_kwh"] for phase in measured]
        row["gpu_energy_kwh"] = sum(energy) if energy and all(e is not None for e in energy) else None
        row["measured_window_seconds"] = sum(phase["duration_seconds"] for phase in measured) if measured else None
        row["mean_gpu_power_w"] = (
            row["gpu_energy_kwh"] * 3.6e6 / row["measured_window_seconds"]
            if (row["gpu_energy_kwh"] is not None and row["measured_window_seconds"])
            else None
        )
        rows.append(row)
    if rows:
        with (root / "episodes.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {
        "episodes": len(rows),
        "complete": sum(row["status"] == "complete" for row in rows),
        "failed_requests": sum(row["failed_requests"] for row in rows),
        "truncated_after_dictionary_requests": sum(row["truncated_after_dictionary_requests"] for row in rows),
        "truncated_without_dictionary_requests": sum(row["truncated_without_dictionary_requests"] for row in rows),
        "task_errors": task_errors,
        "task_statuses": task_statuses,
        "episode_errors": {row["id"]: row["error"] for row in rows if row.get("error")},
        **({"continued_from": allocation_data["continued_from"]["allocation"],
            "excluded_prior_episode_attempts": allocation_data["excluded_prior_episode_attempts"]}
           if "continued_from" in allocation_data else {}),
        "output": str(root / "episodes.csv"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "continue", "preflight", "batch", "episode", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("pilot", "collection", "diagnostic"), default="pilot")
    parser.add_argument("--replay", type=Path, nargs=3, metavar="REQUESTS_JSONL")
    parser.add_argument("--episode-minutes", type=float,
                        help="Episode wall limit: plan defaults to 45; continue inherits or explicitly extends it")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--from", dest="previous", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--model", help="Model key from experiment.yaml's models table")
    parser.add_argument("--episodes-per-job", type=int, help="Split each randomized block into jobs of this size")
    parser.add_argument("--translations", type=Path, help="Frozen corpus directory matching translations_sha256")
    parser.add_argument("--games", help="continue: comma-separated games to continue, e.g. pd")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == "plan":
        result = plan(root, args.stage, 45 if args.episode_minutes is None else args.episode_minutes,
                      args.pilot.resolve() if args.pilot else None, args.replay, args.model,
                      args.episodes_per_job, args.translations.resolve() if args.translations else None)
    elif args.command == "continue":
        if args.previous is None:
            parser.error("continue requires --from pointing to the preserved collection")
        result = continue_collection(root, args.previous.resolve(), args.episode_minutes,
                                     args.games.split(",") if args.games else None)
    elif args.command == "preflight":
        begin = preflight(root, args.index)
        if begin is not None:
            print(begin)
            raise SystemExit(3)
        result = None
    elif args.command == "batch":
        result = batch(root, args.index)
    elif args.command == "episode":
        result = episode(root, args.index)
    else:
        result = report(root)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
