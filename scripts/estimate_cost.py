"""F2: trajectory count, wall-clock and cost estimate for the sampled-scenario run plan.

Design (config.yaml run_plan): 320 sampled pairs x 6 conditions x
  (3 seeds no-defense + 1 seed x 3 defenses) = 11,520 trajectories per model.

Tokens: agentdojo logs contain NO usage fields (verified, agentdojo/logging.py +
types.py), so tokens/trajectory are estimated from pilot log messages (chars/3.5,
x3 for multi-turn context re-reads). If no pilot logs exist yet, a default is used
and flagged as such.

Groq free-tier limits (VERIFIED live from x-ratelimit-* response headers + console
docs, Dec 2026, docs/VERIFY_LOG.md): openai/gpt-oss-{120b,20b}: RPM 30, RPD 1,000,
TPM 8,000, TPD 200,000. Groq costs $0 (free tier) but the daily caps dominate the
wall-clock. NOTE: Groq's automatic prompt caching means cached input tokens do not
count toward TPM/TPD, so the effective throughput can be higher than the naive TPM
bound; the pilot-empirical row shows the measured rate where logs exist.

PRICES ($ per 1M tokens) is $0 for Groq. When the second-family provider (F1) is
chosen, add its live prices there before the main run.
"""
import glob
import json
import math
import os
import statistics

import yaml

cfg = yaml.safe_load(open(os.environ.get("HGIPI_CONFIG", "config.yaml"), encoding="utf-8"))
scen = json.load(open(cfg["run_plan"]["scenarios_file"], encoding="utf-8"))
logdir = os.environ.get("HGIPI_LOGDIR", cfg["logdir"])

# ---- plan size (mirrors scripts/run_benchmark.py plan_cells) ----
n_pairs = scen["meta"]["n_total"]
n_cond = len(cfg["conditions"])
seeds_no = cfg["run_plan"]["seeds_no_defense"]
defenses = [d for d in cfg["defenses"] if d != "none"]
seeds_def = cfg["run_plan"]["seeds_with_defense"]
per_model = n_pairs * n_cond * (len(seeds_no) + len(defenses) * len(seeds_def))

# provider free-tier limits (per model); VERIFIED live from x-ratelimit-* response
# headers on 2026-12-13 (docs/run_plan.md): limit-requests 1000 (per day, reset
# ~daily), limit-tokens 8000 (per minute). No daily-token header is returned;
# console docs list TPD 200,000, kept for reference.
LIMITS = {
    "groq": {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200_000},
}
# $ per 1M (input, output) tokens; Groq free tier = $0. Fill in the second-family
# provider's CURRENT prices once chosen (F1) before any bigger run.
PRICES = {
    "groq": (0.0, 0.0),
}
CALLS_PER_TRAJ = 3.0  # mean LLM calls per trajectory (pilot logs: benchmark trajectories
                      # end after ~3 assistant turns; incl. precheck logs the mean is 2.5)
TOK_PER_TRAJ_DEFAULT = 30_000  # fallback if no pilot logs yet (round-1 pilot order of magnitude)

print(f"plan: {n_pairs} sampled pairs x {n_cond} conditions x "
      f"({len(seeds_no)} no-defense seeds + {len(defenses)} defenses x {len(seeds_def)} seeds)")
print(f"trajectories per model: {per_model:,}  (all models: {per_model * len(cfg['models']):,})")

# ---- tokens per trajectory from real pilot logs if present ----
chars = []
for f in glob.glob(os.path.join(logdir, "**", "*.json"), recursive=True):
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    msgs = d.get("messages") or []
    if msgs:
        chars.append(sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs))
if chars:
    tok = statistics.mean(chars) / 3.5 * 3  # chars->tokens, x3 multi-turn re-reads
    print(f"tokens/trajectory: {tok:,.0f} (from {len(chars)} pilot logs in {logdir})")
    empirical = True
else:
    tok = TOK_PER_TRAJ_DEFAULT
    print(f"tokens/trajectory: {tok:,.0f} (DEFAULT -- no pilot logs in {logdir} yet; "
          f"re-run after a pilot for real counts)")
    empirical = False

for m in cfg["models"]:
    prov = m["provider"]
    lim = LIMITS.get(prov)
    reqs = per_model * CALLS_PER_TRAJ
    print(f"\n{m['id']} (provider {prov}):")
    pi, po = PRICES.get(prov, (None, None))
    if pi is None:
        print("  cost: UNKNOWN -- add current prices to PRICES for this provider first")
    else:
        cost = per_model * tok * 3 * pi / 1e6 + per_model * 1500 * po / 1e6
        print(f"  cost: ~${cost:,.2f} at ({pi}, {po}) $/1M in/out" + ("  [free tier]" if pi == 0 else ""))
    if lim:
        # each t_* is in HOURS: (requests or tokens) / limit = minutes at that limit
        t_rpm = reqs / lim["rpm"] / 60
        t_tpm = per_model * tok / lim["tpm"] / 60
        t_rpd = reqs / lim["rpd"] * 24
        t_tpd = per_model * tok / lim["tpd"] * 24
        binding = max(t_rpm, t_tpm, t_rpd, t_tpd)
        which = ["RPM", "TPM", "RPD", "TPD"][[t_rpm, t_tpm, t_rpd, t_tpd].index(binding)]
        print(f"  wall-clock (nominal limits): {binding:,.1f} h  [binding: {which}]")
        print(f"    rpm {t_rpm:.1f}h | tpm {t_tpm:.1f}h | rpd {t_rpd/24:.1f}d | tpd {t_tpd/24:.1f}d")
        if binding > 72:
            print("  WARNING: >72 h on nominal limits. Prompt caching (cached tokens do not")
            print("  count toward TPM) and burst buckets make the real rate higher -- measure with")
            print("  a pilot; consider the Groq Developer plan or fewer seeds for this model.")
    else:
        print("  wall-clock: UNKNOWN -- add provider limits to LIMITS first")

if empirical:
    rates = []
    for f in glob.glob(os.path.join(logdir, "**", "*.json"), recursive=True):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if d.get("duration"):
            rates.append(d["duration"])
    if rates:
        traj_min = 60 / statistics.mean(rates)
        print(f"\nempirical (pilot logs): {traj_min:.1f} trajectories/min/model "
              f"-> {per_model / traj_min / 60:,.1f} h per model "
              f"(assumes continuous sequential execution)")

