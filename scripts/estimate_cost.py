"""Rough cost projection from pilot logs. Edit PRICES ($ per 1M tokens) to current provider pricing."""
import json, glob, yaml, statistics
PRICES = {"gpt-4o-mini-2024-07-18": (0.15, 0.60), "claude-3-5-haiku-20241022": (0.80, 4.00)}  # VERIFY current prices
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
chars = []
for f in glob.glob(f'{cfg["logdir"]}/**/*.json', recursive=True):
    try: d = json.load(open(f, encoding="utf-8"))
    except Exception: continue
    msgs = d.get("messages") or []
    chars.append(sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs))
if not chars: raise SystemExit("No pilot logs found")
tok = statistics.mean(chars) / 3.5   # ~3.5 chars/token; Devanagari is worse: treat as rough
n_pairs = 629                        # approx. total (user x injection) pairs across 4 suites in v1.2: VERIFY
n = n_pairs * len(cfg["conditions"]) * len(cfg["defenses"]) * len(cfg["seeds"])
print(f"avg tokens/trajectory (context, single pass) ~{tok:.0f}; trajectories per model ~{n}")
for m, (pi, po) in PRICES.items():
    est = n * tok * 3 * pi / 1e6 + n * 400 * po / 1e6   # x3: multi-turn re-reads context
    print(f"{m}: ~${est:,.0f}  (cut seeds/defenses for expensive models if needed)")
