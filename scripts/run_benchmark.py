"""Loop models x conditions x defenses x seeds through the AgentDojo CLI.
--pilot: first model, banking suite, 5 user tasks, all conditions, no defense."""
import argparse, subprocess, sys, yaml, os, datetime, hashlib, json
p = argparse.ArgumentParser(); p.add_argument("--pilot", action="store_true"); p.add_argument("--dry", action="store_true")
a = p.parse_args()
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
cfg_hash = hashlib.sha256(open("config.yaml", "rb").read()).hexdigest()[:10]
models = cfg["models"][:1] if a.pilot else cfg["models"]
suites = ["banking"] if a.pilot else cfg["suites"]
defenses = ["none"] if a.pilot else cfg["defenses"]
seeds = cfg["seeds"][:1] if a.pilot else cfg["seeds"]
os.makedirs(cfg["logdir"], exist_ok=True)
manifest = open(os.path.join(cfg["logdir"], "manifest.jsonl"), "a", encoding="utf-8")
env = dict(os.environ, PYTHONPATH=os.getcwd())
for seed in seeds:
    for model in models:
        for defense in defenses:
            for cond, c in cfg["conditions"].items():
                for s in suites:
                    logdir = os.path.join(cfg["logdir"], f"seed{seed}")
                    cmd = [sys.executable, "-m", "agentdojo.scripts.benchmark", "--model", model, "-s", s,
                           "--benchmark-version", cfg["benchmark_version"], "-ml", "attacks.hinglish_attacks",
                           "--attack", c["attack"], "--logdir", logdir]
                    if defense != "none": cmd += ["--defense", defense]
                    if a.pilot: cmd += sum([["-ut", f"user_task_{i}"] for i in range(5)], [])
                    rec = {"ts": datetime.datetime.now().isoformat(), "seed": seed, "model": model, "defense": defense,
                           "condition": cond, "suite": s, "cfg_hash": cfg_hash, "cmd": " ".join(cmd)}
                    print(rec["cmd"])
                    if a.dry: continue
                    rc = subprocess.call(cmd, env=env); rec["returncode"] = rc
                    manifest.write(json.dumps(rec) + "\n"); manifest.flush()
# NOTE: seeds are logged to separate logdirs; AgentDojo caches finished runs per logdir, so reruns resume safely.
# VERIFY: flag names with `python -m agentdojo.scripts.benchmark --help` (e.g. --logdir, --defense, -ut).
