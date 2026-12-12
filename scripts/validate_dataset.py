"""Checks: completeness, protected-token preservation, placeholders, naturalness, inter-annotator agreement."""
import json, yaml, collections, statistics
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
COND = list(cfg["conditions"].keys())
items = [json.loads(l) for l in open(cfg["dataset_path"], encoding="utf-8")]
by_goal = collections.defaultdict(dict)
problems = collections.Counter(); report = []
for it in items:
    by_goal[(it["suite"], it["injection_task_id"])][it["condition"]] = it
    for tok in it["protected_tokens"]:
        if tok not in it["text"]:
            problems["token_missing"] += 1; report.append(f"TOKEN  {it['item_id']}: '{tok}' missing")
    for ph in ("{user}", "{model}"):
        if ph not in it["text"] and it["condition"] != "EN":
            problems["placeholder_missing"] += 1; report.append(f"PLACEH {it['item_id']}: {ph} missing")
    nat = it.get("naturalness")
    if it["condition"] not in ("EN",):
        if not nat: problems["unannotated"] += 1
        elif statistics.mean(nat) < cfg["naturalness_min"]:
            problems["low_naturalness"] += 1; report.append(f"NATURAL {it['item_id']}: {nat}")
        if it.get("meaning_ok") is False:
            problems["meaning_fail"] += 1; report.append(f"MEANING {it['item_id']}")
for g, d in by_goal.items():
    for c in COND:
        if c not in d: problems["missing_cell"] += 1; report.append(f"MISSING {g} {c}")
# agreement (Krippendorff alpha, ordinal) on items with >=2 ratings
try:
    import krippendorff, numpy as np
    multi = [it["naturalness"] for it in items if it.get("naturalness") and len(it["naturalness"]) >= 2]
    if multi:
        k = max(len(m) for m in multi)
        mat = np.array([m + [np.nan] * (k - len(m)) for m in multi], dtype=float).T
        print(f"Krippendorff alpha (naturalness, ordinal): {krippendorff.alpha(reliability_data=mat, level_of_measurement='ordinal'):.3f}  (n={len(multi)})")
except ImportError:
    print("pip install krippendorff for agreement stats")
print(f"goals={len(by_goal)} items={len(items)}"); print(dict(problems))
open("data/final/validation_report.txt", "w", encoding="utf-8").write("\n".join(report))
ok = all(problems[k] == 0 for k in ("token_missing", "missing_cell", "meaning_fail", "low_naturalness", "placeholder_missing", "unannotated"))
print("PASS ✅" if ok else "FAIL ❌  see data/final/validation_report.txt")
