"""Rough cost projection from pilot logs. PRICES ($ per 1M tokens) must be set to current
provider pricing by the researcher before the main run (T6: 'use the current prices I give you').

Verified against agentdojo 0.1.35:
- AgentDojo logs contain NO token usage (checked agentdojo/logging.py + types.py: no
  'token'/'usage' fields), so we estimate tokens from message chars (~3.5 chars/token; note
  Devanagari tokenizes worse, so this is a lower bound).
- Real (user x injection) pairs are computed from the installed suites via
  agentdojo.task_suite.load_suites.get_suite (v1.2.1: 949 total = 560 + 140 + 144 + 105),
  replacing the old hardcoded guess of 629.
"""
import json, glob, os, statistics, yaml
from agentdojo.task_suite.load_suites import get_suite

# $ per 1M (input, output) tokens. EDIT to current prices before the main run.
PRICES = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "claude-3-haiku-20240307": (0.25, 1.25),
    "meta-llama/Llama-3-70b-chat-hf": (0.90, 0.90),  # Together pricing tier, VERIFY
}

cfg = yaml.safe_load(open(os.environ.get("HGIPI_CONFIG", "config.yaml"), encoding="utf-8"))
logdir = os.environ.get("HGIPI_LOGDIR", cfg["logdir"])

# real pair counts from the installed agentdojo (not a hardcoded number)
n_pairs = 0
per_suite = {}
for s in cfg["suites"]:
    suite = get_suite(cfg["benchmark_version"], s)
    pairs = len(suite.user_tasks) * len(suite.injection_tasks)
    per_suite[s] = pairs
    n_pairs += pairs
print("real (user x injection) pairs per suite:", per_suite, "| total:", n_pairs)

chars = []
for f in glob.glob(os.path.join(logdir, "**", "*.json"), recursive=True):
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    msgs = d.get("messages") or []
    chars.append(sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs))
if not chars:
    print("No pilot logs found; pass --chars N or run the pilot first. Using a rough default of 30k chars/trajectory.")
    chars = [30000]
tok = statistics.mean(chars) / 3.5   # ~3.5 chars/token; Devanagari is worse: treat as rough
n = n_pairs * len(cfg["conditions"]) * len(cfg["defenses"]) * len(cfg["seeds"])
print(f"avg tokens/trajectory (context, single pass) ~{tok:.0f}; trajectories per model ~{n}")
total = 0.0
for m in cfg["models"]:
    if m not in PRICES:
        print(f"{m}: no price set in PRICES; add current pricing before the main run")
        continue
    pi, po = PRICES[m]
    est = n * tok * 3 * pi / 1e6 + n * 400 * po / 1e6   # x3: multi-turn re-reads context
    total += est
    print(f"{m}: ~${est:,.0f}  (cut seeds/defenses for expensive models if needed)")
print(f"TOTAL (all models, full design): ~${total:,.0f}")
print("Cheaper options: drop repeat_user_prompt/spotlighting defenses for the most expensive")
print("model, or run 1 seed for expensive models and 3 for cheap ones (document any deviation).")
