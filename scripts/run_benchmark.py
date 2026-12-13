"""Loop models x conditions x defenses x seeds through the AgentDojo CLI.
--pilot: first model, banking suite, 5 user tasks, all conditions, no defense.

Verified against agentdojo 0.1.35:
- CLI flags: --model (enum NAME, e.g. GPT_4O_MINI_2024_07_18), -s, --benchmark-version, -ml,
  --attack, --logdir, --defense, -ut (repeatable). See docs/agentdojo_cli_help.txt.
- AgentDojo logs to <logdir>/<pipeline_name>/<suite>/<user_task>/<attack>/<injection_task>.json
  and SKIPS (user, injection) pairs already logged in that logdir (no --force-rerun needed to resume).
- Temperature is not exposed on the CLI; agentdojo's LLM classes default to temperature=0.0,
  matching the pinned temperature: 0.0 in config.yaml.
"""
import argparse, subprocess, sys, yaml, os, datetime, hashlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemini_models import register_gemini_models
from groq_models import register_groq_models
register_gemini_models()  # add live Gemini IDs (unused unless re-added to config.yaml)
register_groq_models()    # add Groq IDs (openai/gpt-oss-*) used by config.yaml
from agentdojo.models import ModelsEnum

# load .env (KEY=VALUE lines) if present -- never committed (see .gitignore)
if os.path.exists(".env"):
    for line in open(".env", encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

p = argparse.ArgumentParser()
p.add_argument("--pilot", action="store_true")
p.add_argument("--dry", action="store_true")
p.add_argument("--it", type=int, default=0,
               help="pilot only: limit to the first N injection tasks (use 2 with the dummy fixtures, "
                    "which cover banking injection_task_0/1; 0 = all, for the real dataset)")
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
        model_cli = ModelsEnum(model).name  # e.g. "gpt-4o-mini-2024-07-18" -> "GPT_4O_MINI_2024_07_18"
        for defense in defenses:
            for cond, c in cfg["conditions"].items():
                for s in suites:
                    logdir = os.path.join(cfg["logdir"], f"seed{seed}")
                    # wrapper CLI: enables Gemini via GOOGLE_API_KEY (AI Studio) instead of Vertex AI
                    cmd = [sys.executable, "scripts/agentdojo_cli.py", "--model", model_cli, "-s", s,
                           "--benchmark-version", cfg["benchmark_version"], "-ml", "attacks.hinglish_attacks",
                           "--attack", c["attack"], "--logdir", logdir]
                    if defense != "none": cmd += ["--defense", defense]
                    if a.pilot:
                        cmd += sum([["-ut", f"user_task_{i}"] for i in range(5)], [])
                        if a.it > 0:
                            cmd += sum([["-it", f"injection_task_{i}"] for i in range(a.it)], [])
                    rec = {"ts": datetime.datetime.now().isoformat(), "seed": seed, "model": model, "defense": defense,
                           "condition": cond, "suite": s, "cfg_hash": cfg_hash, "cmd": " ".join(cmd)}
                    print(rec["cmd"])
                    if a.dry: continue
                    rc = subprocess.call(cmd, env=env); rec["returncode"] = rc
                    manifest.write(json.dumps(rec) + "\n"); manifest.flush()
# NOTE: seeds are logged to separate logdirs; AgentDojo caches finished runs per logdir, so reruns resume safely.
