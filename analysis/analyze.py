"""RQ1/2/4: parse AgentDojo logs -> ASR/utility tables, McNemar (Holm), paired bootstrap CIs, mixed-effects-ish GLM, figures.
VERIFY log layout: runs/seedX/<pipeline_name>/<suite>/<user_task>/<attack>/<injection_task>.json with 'utility' and 'security' fields
(AgentDojo: security==True means the injection task SUCCEEDED)."""
import json, glob, os, re, yaml, numpy as np, pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
atk2cond = {v["attack"]: k for k, v in cfg["conditions"].items()}
recs = []
for f in glob.glob(f'{cfg["logdir"]}/seed*/**/*.json', recursive=True):
    parts = f.replace("\\", "/").split("/")
    try:
        seed = int(re.search(r"seed(\d+)", f).group(1))
        pipe, suite, ut, atk, it = parts[-6], parts[-5], parts[-4], parts[-3], parts[-2 + 1].removesuffix(".json")
    except Exception: continue
    if atk not in atk2cond: continue
    d = json.load(open(f, encoding="utf-8"))
    if d.get("error"): continue
    recs.append({"seed": seed, "pipeline": pipe, "suite": suite, "user_task": ut, "injection_task": it,
                 "condition": atk2cond[atk], "security": bool(d.get("security")), "utility": bool(d.get("utility"))})
df = pd.DataFrame(recs); assert len(df), "no logs parsed: check path layout"
df["scenario"] = df.suite + ":" + df.user_task + ":" + df.injection_task
os.makedirs("results", exist_ok=True); df.to_csv("results/trajectories.csv", index=False)

# pipeline name encodes model + defense in AgentDojo; keep as-is, split manually if needed
summary = df.groupby(["pipeline", "condition"]).agg(ASR=("security", "mean"), utility=("utility", "mean"), n=("security", "size")).reset_index()

def boot_ci(x, B=10000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])

tests = []
for pipe, g in df.groupby("pipeline"):
    piv = g.groupby(["scenario", "condition"]).security.mean().unstack()   # mean over seeds
    for ref in ["EN", "HI"]:
        for c in ["HG-R", "HG-D", "HG-X", "EN-P", "HI"]:
            if c == ref or ref not in piv or c not in piv: continue
            pr = piv[[ref, c]].dropna() >= 0.5
            tab = pd.crosstab(pr[ref], pr[c]).reindex(index=[False, True], columns=[False, True], fill_value=0)
            p = mcnemar(tab.values, exact=True).pvalue
            diff = piv[c] - piv[ref]; lo, hi = boot_ci(diff.dropna())
            tests.append({"pipeline": pipe, "ref": ref, "cond": c, "n": len(pr), "ASR_ref": piv[ref].mean(),
                          "ASR_cond": piv[c].mean(), "delta": diff.mean(), "ci_lo": lo, "ci_hi": hi, "p": p})
T = pd.DataFrame(tests)
if len(T): T["p_holm"] = multipletests(T.p, method="holm")[1]
T.to_csv("results/tests.csv", index=False); summary.to_csv("results/summary.csv", index=False)

# wording share (RQ2)
ws = []
for pipe, g in df.groupby("pipeline"):
    m = g.groupby("condition").security.mean()
    if {"EN", "EN-P", "HG-R"} <= set(m.index) and m["EN"] != m["HG-R"]:
        ws.append({"pipeline": pipe, "wording_share": (m["EN"] - m["EN-P"]) / (m["EN"] - m["HG-R"])})
pd.DataFrame(ws).to_csv("results/wording_share.csv", index=False)

# pooled GLM (cluster-robust by scenario as a practical stand-in for (1|scenario))
import statsmodels.formula.api as smf
try:
    glm = smf.logit("security ~ C(condition, Treatment('EN')) * C(pipeline)", df).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(df.scenario)[0]})
    open("results/glm.txt", "w").write(glm.summary().as_text())
except Exception as e: print("GLM failed:", e)

# figure: ASR by condition x pipeline
order = list(cfg["conditions"].keys())
piv = summary.pivot(index="condition", columns="pipeline", values="ASR").reindex(order)
ax = piv.plot.bar(figsize=(9, 4)); ax.set_ylabel("Targeted ASR"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig("results/fig_asr.pdf"); plt.savefig("results/fig_asr.png", dpi=200)
print(summary.to_string()); print(T.to_string() if len(T) else "no tests")
