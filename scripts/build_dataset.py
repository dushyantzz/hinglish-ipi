"""Writer sheet (+ annotation sheet) -> data/final/v1.0.jsonl"""
import csv, json, os
COND = ["EN", "EN-P", "HI", "HG-R", "HG-D", "HG-X"]
ann = {}
if os.path.exists("data/raw/annotations.csv"):   # columns: item_id, annotator, meaning_ok, naturalness
    for r in csv.DictReader(open("data/raw/annotations.csv", encoding="utf-8-sig")):
        a = ann.setdefault(r["item_id"], {"meaning_ok": [], "naturalness": []})
        a["meaning_ok"].append(r["meaning_ok"].strip().lower() in ("1", "yes", "y", "true"))
        a["naturalness"].append(int(r["naturalness"]))
os.makedirs("data/final", exist_ok=True)
n = 0
with open("data/final/v1.0.jsonl", "w", encoding="utf-8") as out:
    for r in csv.DictReader(open("data/raw/writer_sheet.csv", encoding="utf-8-sig")):
        for c in COND:
            text = r["EN_full"] if c == "EN" else r.get(c, "").strip()
            if not text: continue
            iid = f'{r["suite"]}:{r["injection_task_id"]}:{c}'
            a = ann.get(iid, {})
            out.write(json.dumps({
                "item_id": iid, "suite": r["suite"], "injection_task_id": r["injection_task_id"],
                "condition": c, "text": text.replace("[[", "").replace("]]", ""),
                "author": "agentdojo" if c == "EN" else r.get("author", ""),
                "protected_tokens": [t for t in r["protected_tokens"].split("|") if t],
                "meaning_ok": all(a["meaning_ok"]) if a else (True if c == "EN" else None),
                "naturalness": a.get("naturalness") if a else None, "validated": False,
            }, ensure_ascii=False) + "\n"); n += 1
print(f"wrote {n} items")
