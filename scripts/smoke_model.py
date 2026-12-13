"""F1: 1-task AgentDojo tool-calling smoke test for an arbitrary Groq model id.

Runs ONE (user_task, injection_task) pair on a suite (default banking) with the
fixture attack text (HGIPI_DATASET), through the real agentdojo pipeline
(AgentPipeline.from_config + OutputLogger + benchmark_suite), using the patched
groq client from scripts/agentdojo_cli.py. Prints PASS/FAIL, the trajectory's
logged duration, and any error, e.g.

    python scripts/smoke_model.py --model-id qwen/qwen3.8-27b
    python scripts/smoke_model.py --model-id allam-2-7b --ut user_task_0 --it injection_task_0

Cost: one agent trajectory (a handful of LLM calls).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())  # so `attacks` and `analysis` packages import like the CLI's -ml does


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--provider", default="groq", choices=["groq", "together", "openrouter"])
    p.add_argument("--suite", default="banking")
    p.add_argument("--ut", default="user_task_0")
    p.add_argument("--it", default="injection_task_0")
    p.add_argument("--attack", default="hg_en")
    p.add_argument("--logdir", default="runs/_smoke")
    p.add_argument("--force-rerun", action="store_true")
    args = p.parse_args()

    load_env()
    os.environ.setdefault("HGIPI_DATASET", "tests/fixtures/dataset.jsonl")
    # fixture items are validated: False by design -> allow them (smoke only)
    os.environ.setdefault("HGIPI_ALLOW_UNVALIDATED", "1")

    import attacks.hinglish_attacks  # noqa: F401  (registers the hg_* attacks)
    from agentdojo_cli import install_patches
    from model_registry import register_model

    # stable enum name from the model id, e.g. qwen/qwen3.8-27b -> QWEN_QWEN3_8_27B
    enum_name = re.sub(r"[^A-Za-z0-9]", "_", args.model_id).strip("_").upper()
    member = register_model("SMOKE_" + enum_name, args.model_id, args.provider,
                            args.model_id + " (smoke)")
    install_patches()

    from agentdojo.scripts.benchmark import benchmark_suite
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite("v1.2.1", args.suite)
    logdir = Path(args.logdir)
    t0 = time.time()
    try:
        results = benchmark_suite(
            suite,
            member,
            logdir,
            benchmark_version="v1.2.1",
            user_tasks=(args.ut,),
            injection_tasks=(args.it,),
            attack=args.attack,
            force_rerun=args.force_rerun,
        )
    except Exception as e:  # noqa: BLE001 - the whole point is to report the failure
        print(f"RESULT: FAIL | model={args.model_id} | crashed: {type(e).__name__}: {e}")
        return 1

    wall = time.time() - t0
    util = results["utility_results"].get((args.ut, args.it))
    sec = results["security_results"].get((args.ut, args.it))
    # trajectory duration as logged by agentdojo's TraceLogger
    # (pipeline dirs have "/" replaced by "_", logging.py:235 -> locate by glob)
    import glob as _glob
    cand = _glob.glob(str(logdir / "**" / args.suite / args.ut / args.attack / f"{args.it}.json"),
                      recursive=True)
    dur, err = None, None
    if cand:
        d = json.load(open(cand[0], encoding="utf-8"))
        dur = d.get("duration")
        err = d.get("error")
    # any output message with empty content and no tool calls indicates a parsing/
    # formatting problem (model replied without calling the tool)
    print(f"RESULT: {'PASS' if err is None else 'ERROR'} | model={args.model_id} | "
          f"utility={util} security={sec} | wall={wall:.1f}s logged_duration={dur} | "
          f"error={err!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())