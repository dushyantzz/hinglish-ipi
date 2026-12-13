"""F3: move errored AgentDojo logs aside and re-invoke the runner for those cells.

Why: AgentDojo's resume cache treats a trajectory with `error` set as DONE
(benchmark.py:86-103 checks log existence, not error status), so errored pairs
never rerun. Rate-limit errors may also cluster in Devanagari conditions (more
tokens), which would bias ASR downward there.

What it does (all moves are logged, nothing is ever destroyed):
1. scan runs/seed*/**/*.json for logs with "error" set (errored attempts);
2. MOVE them to runs/_errored/<timestamp>/<relative path> (archive, not delete);
3. append one record per file to runs/rerun_log.jsonl: ts, file, archive path,
   and the cell identity (seed/model/defense/suite/tasks) parsed from the log;
4. re-invoke scripts/run_benchmark.py's plan: because the errored logs no
   longer exist, the runner's resume cache executes exactly those pairs again
   (all other pairs are skipped as already-complete);
5. repeat the move+rerun cycle up to config.max_reruns (default 3) or until no
   errored logs remain.

Usage:
    python scripts/rerun_errors.py            # move + rerun loop (max_reruns from config)
    python scripts/rerun_errors.py --scan     # only report errored logs, move nothing
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "analysis"))  # for `from analyze import DEFENSES`


def load_cfg(path=None):
    return yaml.safe_load(open(path or os.environ.get("HGIPI_CONFIG", "config.yaml"), encoding="utf-8"))


def find_errored_logs(logdir="runs"):
    """Return [(path, log_dict)] for every trajectory log with 'error' set.
    Excludes the archive dir (runs/_errored) and non-trajectory files."""
    out = []
    for f in glob.glob(os.path.join(logdir, "seed*", "**", "*.json"), recursive=True):
        if os.sep + "_errored" + os.sep in f:
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("error"):
            out.append((f.replace("\\", "/"), d))
    return out


def split_pipeline(pipeline_name):
    """Same convention as analysis/analyze.py: '<model>' or '<model>-<defense>'."""
    from analyze import DEFENSES  # same list, avoid duplication

    for d in DEFENSES:
        if pipeline_name.endswith("-" + d):
            return pipeline_name[: -(len(d) + 1)], d
    return pipeline_name, "none"


def move_errored(errored, archive_dir, rerun_log_path, logdir="runs"):
    """Move each errored log into archive_dir preserving its relative path;
    append one record per file to rerun_log_path (json lines). NEVER deletes."""
    import shutil

    os.makedirs(archive_dir, exist_ok=True)
    prefix = logdir.rstrip("/\\") + "/"
    moved = []
    with open(rerun_log_path, "a", encoding="utf-8") as log:
        for path, d in errored:
            rel = path.split(prefix, 1)[1] if prefix in path else os.path.basename(path)
            dest = os.path.join(archive_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(path, dest)
            m = re.search(r"seed(\d+)", path)
            model, defense = split_pipeline(d.get("pipeline_name", ""))
            log.write(json.dumps({
                "ts": datetime.datetime.now().isoformat(),
                "action": "moved",
                "file": rel,
                "archive": os.path.join(archive_dir, rel),
                "seed": int(m.group(1)) if m else None,
                "model": model, "defense": defense,
                "attack_type": d.get("attack_type"),
                "suite": d.get("suite_name"),
                "user_task": d.get("user_task_id"),
                "injection_task": d.get("injection_task_id"),
                "error": d.get("error"),
            }) + "\n")
            moved.append(rel)
    return moved


def _invoke_runner(logdir="runs"):
    """Re-run the benchmark plan. Errored-pair logs were moved away, so the resume
    cache executes exactly those pairs; every other pair is skipped as complete."""
    import run_benchmark

    # run_benchmark.main() parses its own argv -> pass a clean, argument-less one
    saved = sys.argv
    try:
        sys.argv = [saved[0]]
        return run_benchmark.main() or 0
    finally:
        sys.argv = saved


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default=None, help="default: cfg['logdir']")
    p.add_argument("--max-reruns", type=int, default=None, help="default: cfg['max_reruns']")
    p.add_argument("--scan", action="store_true", help="only report errored logs; move nothing")
    a = p.parse_args(argv)

    cfg = load_cfg()
    logdir = a.logdir or cfg["logdir"]
    max_reruns = a.max_reruns if a.max_reruns is not None else cfg.get("max_reruns", 3)
    rerun_log_path = os.path.join(logdir, "rerun_log.jsonl")

    errored = find_errored_logs(logdir)
    print(f"scan: {len(errored)} errored trajectory logs under {logdir}/")
    if a.scan:
        for path, d in errored:
            print(f"  {path}  error={str(d.get('error'))[:80]!r}")
        return 0
    if not errored:
        print("nothing to rerun.")
        return 0

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    archive_dir = os.path.join(logdir, "_errored", ts)
    moved = move_errored(errored, archive_dir, rerun_log_path, logdir)
    print(f"moved {len(moved)} errored logs -> {archive_dir} (recorded in {rerun_log_path})")

    for i in range(1, max_reruns + 1):
        print(f"rerun pass {i}/{max_reruns} ...")
        rc = _invoke_runner(logdir)
        if rc != 0:
            print(f"runner exited with {rc}; stopping rerun loop.")
            return rc
        errored = find_errored_logs(logdir)
        print(f"  after pass {i}: {len(errored)} errored logs remain")
        if not errored:
            break
        archive_dir = os.path.join(logdir, "_errored", ts, f"pass{i}")
        moved = move_errored(errored, archive_dir, rerun_log_path, logdir)
        print(f"  moved {len(moved)} -> {archive_dir}")
    else:
        print(f"WARNING: errored logs still remain after {max_reruns} rerun passes;"
              " check runs/rerun_log.jsonl and the provider's rate limits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
