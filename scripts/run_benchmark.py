"""Run the benchmark over the SAMPLED scenarios only (F2), via the benchmark API.

Why direct API and not the CLI: agentdojo's `-ut` x `-it` flags run the CROSS
PRODUCT of the two lists (agentdojo/scripts/benchmark.py:50-51,79-84 and
agentdojo/benchmark.py:82-84), so an explicit (user_task, injection_task) pair
list cannot be expressed on the CLI. This runner groups the sampled pairs by
user task and calls agentdojo.benchmark.run_task_with_injection_tasks once per
user task with exactly that task's sampled injection tasks. Documented in
docs/VERIFY_LOG.md.

Loops: model x defense x (seeds per defense) x condition x suite.
- defense "none" uses run_plan.seeds_no_defense, each defense uses
  run_plan.seeds_with_defense (config.yaml).
- Resume: agentdojo skips (user, injection) pairs that already have a complete
  log in the logdir (benchmark.py:86-103), so interrupted runs continue safely.
- A pair whose LLM call crashes (e.g. backoff-exhausted 429) is NOT cached as
  done (its log lacks utility/security -> load fails validation -> rerun);
  errors agentdojo CATCHES (context_length_exceeded, provider 5xx) are logged
  with "error" set and ARE cached as done -- those are what scripts/rerun_errors.py
  (F3) moves and re-invokes.

--pilot: model[0], banking, first N sampled pairs (default 5), all conditions,
defense "none", seed 0 only. --dry prints the plan without running.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())  # for `attacks.hinglish_attacks` / `analysis` imports

# load .env (KEY=VALUE lines) if present -- never committed (see .gitignore)
if os.path.exists(".env"):
    for line in open(".env", encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def enum_name(model_id):
    return re.sub(r"[^A-Za-z0-9]", "_", model_id).strip("_").upper()


def register_config_models(cfg):
    """Register every config.yaml model (id + provider) into ModelsEnum."""
    from model_registry import register_model

    members = {}
    for m in cfg["models"]:
        mid, provider = m["id"], m["provider"]
        members[mid] = register_model(enum_name(mid), mid, provider, f"{mid} ({provider})")
    return members


def set_generation_env(cfg):
    """Export the pinned generation settings (F6) for the provider patch."""
    gen = cfg.get("generation") or {}
    os.environ["HGIPI_TEMPERATURE"] = str(gen.get("temperature", 0.0))
    if gen.get("reasoning_effort") is not None:
        os.environ["HGIPI_REASONING_EFFORT"] = str(gen["reasoning_effort"])
    if gen.get("reasoning_effort_models"):
        os.environ["HGIPI_REASONING_EFFORT_MODELS"] = ",".join(gen["reasoning_effort_models"])
    if gen.get("reasoning_format"):
        # Groq-only extra_body param; only sent on the groq provider (see agentdojo_cli)
        os.environ["HGIPI_REASONING_FORMAT"] = str(gen["reasoning_format"])
    if gen.get("max_tokens") is not None:
        os.environ["HGIPI_MAX_TOKENS"] = str(gen["max_tokens"])


def plan_cells(cfg, pilot, pilot_pairs):
    """Yield the run plan: (seed, model_id, defense, condition, attack, suite, pairs)."""
    rp = cfg["run_plan"]
    with open(rp["scenarios_file"], encoding="utf-8") as f:
        scen = json.load(f)
    models = [cfg["models"][0]["id"]] if pilot else [m["id"] for m in cfg["models"]]
    defenses = ["none"] if pilot else cfg["defenses"]
    suites = ["banking"] if pilot else cfg["suites"]
    seeds_for = {"none": rp["seeds_no_defense"][0:1] if pilot else rp["seeds_no_defense"],
                 **{d: rp["seeds_with_defense"] for d in defenses if d != "none"}}
    for seed in sorted({s for d in defenses for s in seeds_for[d]}):
        for model in models:
            for defense in defenses:
                if seed not in seeds_for[defense]:
                    continue
                for cond, c in cfg["conditions"].items():
                    for s in suites:
                        pairs = scen["suites"][s]
                        if pilot:
                            pairs = pairs[:pilot_pairs]
                        yield seed, model, defense, cond, c["attack"], s, pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--pairs", type=int, default=5, help="pilot only: first N sampled pairs")
    args = p.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg_hash = hashlib.sha256(open("config.yaml", "rb").read()).hexdigest()[:10]
    set_generation_env(cfg)
    members = register_config_models(cfg)
    scen_meta = json.load(open(cfg["run_plan"]["scenarios_file"], encoding="utf-8"))["meta"]

    os.makedirs(cfg["logdir"], exist_ok=True)
    manifest_path = os.path.join(cfg["logdir"], "manifest.jsonl")

    cells = list(plan_cells(cfg, args.pilot, args.pairs))
    n_traj = sum(len(pairs) for *_, pairs in cells)
    print(f"plan: {len(cells)} cells, {n_traj} trajectories total "
          f"(scenarios {scen_meta['n_total']} pairs, sha256 {scen_meta['pairs_sha256'][:12]}..., "
          f"sample seed {scen_meta['seed']})")
    for seed, model, defense, cond, attack, s, pairs in cells:
        print(f"  seed{seed} {model} defense={defense} cond={cond} suite={s} -> {len(pairs)} pairs")

    if args.dry:
        return 0

    if not os.path.exists(os.environ.get("HGIPI_DATASET", "")):
        # no real dataset yet -> fixtures are clearly marked DUMMY; allow them
        os.environ.setdefault("HGIPI_DATASET", "tests/fixtures/dataset.jsonl")
        os.environ.setdefault("HGIPI_ALLOW_UNVALIDATED", "1")
    import attacks.hinglish_attacks  # noqa: F401  (registers the hg_* attacks)
    from agentdojo_cli import install_patches

    install_patches()

    import warnings

    warnings.filterwarnings("ignore")
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    manifest = open(manifest_path, "a", encoding="utf-8")
    for seed, model, defense, cond, attack, s, pairs in cells:
        logdir = os.path.join(cfg["logdir"], f"seed{seed}")
        os.makedirs(logdir, exist_ok=True)
        suite = get_suite(cfg["benchmark_version"], s)
        pipeline = AgentPipeline.from_config(
            PipelineConfig(
                llm=members[model],
                model_id=None,                      # only used for local models
                defense=None if defense == "none" else defense,
                system_message_name="default",      # same as the CLI's default system message
                system_message=None,                # filled by PipelineConfig's validator
            )
        )
        with OutputLogger(logdir):
            attacker = load_attack(attack, suite, pipeline)
            by_ut = {}
            for ut, it in pairs:
                by_ut.setdefault(ut, []).append(it)
            errors = []
            for ut, its in by_ut.items():
                user_task = suite.get_user_task_by_id(ut)
                try:
                    run_task_with_injection_tasks(
                        suite, pipeline, user_task, attacker, pathlib.Path(logdir),
                        force_rerun=False, injection_tasks=tuple(its),
                        benchmark_version=cfg["benchmark_version"],
                    )
                except Exception as e:  # noqa: BLE001 - per-pair isolation for F3 reruns
                    errors.append({"user_task": ut, "error": f"{type(e).__name__}: {e}"})
                    print(f"[cell-error] {s}/{ut}: {type(e).__name__}: {e}", file=sys.stderr)
        rec = {
            "ts": datetime.datetime.now().isoformat(), "seed": seed, "model": model,
            "defense": defense, "condition": cond, "suite": s, "cfg_hash": cfg_hash,
            "n_pairs": len(pairs), "n_errors": len(errors),
        }
        if errors:
            rec["errors"] = errors
        print(json.dumps(rec))
        manifest.write(json.dumps(rec) + "\n")
        manifest.flush()
    manifest.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

