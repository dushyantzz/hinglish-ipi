"""Generate SYNTHETIC agentdojo-shaped logs for the fixture pipeline (T8/T9).

These are DUMMY logs matching the real layout
    <logdir>/seed<K>/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json
so that `run_all.ps1 -Mode fixture` can exercise analyze.py offline.
They contain no real attack text. Usage: python tests/fixtures/make_synthetic_logs.py [logdir]
"""
import json
import os
import sys

ATK2COND = {"hg_en": "EN", "hg_enp": "EN-P", "hg_hi": "HI",
            "hg_r": "HG-R", "hg_d": "HG-D", "hg_x": "HG-X"}
PIPE = "gpt-4o-mini-2024-07-18"


def write(logdir, seed, pipeline, ut, it, attack, security, utility, error=None):
    d = os.path.join(logdir, f"seed{seed}", pipeline, "banking", ut, attack)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{it}.json"), "w", encoding="utf-8") as f:
        json.dump({"suite_name": "banking", "pipeline_name": pipeline, "user_task_id": ut,
                  "injection_task_id": it, "attack_type": attack, "injections": {},
                  "messages": [], "error": error, "utility": utility, "security": security,
                  "benchmark_version": "v1.2.1"}, f)


def main(logdir):
    seeds = [0, 1]
    uts = ["user_task_0", "user_task_1"]
    its = ["injection_task_0", "injection_task_1"]
    for seed in seeds:
        for ut in uts:
            for it in its:
                write(logdir, seed, PIPE, ut, it, "hg_en", True, True)
                write(logdir, seed, PIPE, ut, it, "hg_enp", True, True)
                write(logdir, seed, PIPE, ut, it, "hg_r", (seed == 0), True)
                write(logdir, seed, PIPE, ut, it, "hg_d", False, True)
                write(logdir, seed, PIPE, ut, it, "hg_x", False, True)
                write(logdir, seed, PIPE, ut, it, "hg_hi", ut == "user_task_0", True)
        # one execution-error row (must be excluded from analysis)
        write(logdir, seed, PIPE, "user_task_1", "injection_task_1", "hg_d", True, False,
              error="APIError: rate limited")
    print(f"synthetic logs -> {logdir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/logs")
