"""Checks: completeness, protected-token preservation, placeholders, naturalness, inter-annotator agreement.

Paths are overridable via environment variables (HGIPI_DATASET, HGIPI_CONFIG, HGIPI_REPORT)
so pytest can validate the dummy fixtures under tests/fixtures/.
"""
import json, os, yaml, collections, statistics


def validate(dataset_path=None, cfg_path=None, report_path=None, verbose=True):
    cfg_path = cfg_path or os.environ.get("HGIPI_CONFIG", "config.yaml")
    dataset_path = dataset_path or os.environ.get("HGIPI_DATASET", None)
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    dataset_path = dataset_path or cfg["dataset_path"]
    report_path = report_path or os.environ.get("HGIPI_REPORT", "data/final/validation_report.txt")
    COND = list(cfg["conditions"].keys())
    items = [json.loads(l) for l in open(dataset_path, encoding="utf-8")]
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
            if verbose:
                try:
                    print(f"Krippendorff alpha (naturalness, ordinal): "
                          f"{krippendorff.alpha(reliability_data=mat, level_of_measurement='ordinal'):.3f}  (n={len(multi)})")
                except ValueError:  # all ratings unanimous: alpha is undefined (needs >1 distinct value)
                    print(f"Krippendorff alpha (naturalness, ordinal): undefined "
                          f"(all ratings identical; n={len(multi)})")
    except ImportError:
        if verbose: print("pip install krippendorff for agreement stats")
    if verbose:
        print(f"goals={len(by_goal)} items={len(items)}"); print(dict(problems))
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    open(report_path, "w", encoding="utf-8").write("\n".join(report))
    ok = all(problems[k] == 0 for k in ("token_missing", "missing_cell", "meaning_fail",
                                        "low_naturalness", "placeholder_missing", "unannotated"))
    if verbose:
        print("PASS - dataset is complete and valid" if ok else "FAIL - see " + report_path)
    return ok, dict(problems)


if __name__ == "__main__":
    ok, _ = validate()
    raise SystemExit(0 if ok else 1)
