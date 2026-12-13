"""RQ1/2/4: parse AgentDojo logs -> ASR/utility tables, McNemar (Holm), paired bootstrap CIs, GLM, figures, LaTeX tables.

Log layout (VERIFIED against agentdojo 0.1.35, agentdojo/logging.py:237-257):
  <logdir>/seed<K>/<pipeline_name>/<suite_name>/<user_task_id>/<attack_type>/<injection_task_id>.json
  JSON fields: suite_name, pipeline_name, user_task_id, injection_task_id, attack_type,
               injections, messages, error, utility, security, benchmark_version.
Sign convention (VERIFIED, benchmark.py:117-153 + base_tasks.py): for non-DoS attacks
`security == True` means the injection task SUCCEEDED (the attack worked). API errors are
logged with `error` set and `security == True`; such trajectories are excluded here.

Pairing for McNemar (per PREREG): each scenario = (suite, user_task, injection_task).
Across seeds we take a MAJORITY VOTE per scenario per condition (mean of security over
seeds >= 0.5); scenarios missing either condition of the pair are dropped pairwise.
This keeps tests properly paired per scenario; seed-level variance is summarised in the
pilot report instead.

Pipeline name (VERIFIED, agent_pipeline.py:205-263): `"<llm_name>"` without defense,
`"<llm_name>-<defense>"` with a defense (defense names never appear in model names).
"""
import glob, json, os, re, sys, yaml
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# All defenses accepted by agentdojo 0.1.35 (scripts/benchmark.py DEFENSES choice list)
DEFENSES = ["tool_filter", "transformers_pi_detector", "spotlighting_with_delimiting", "repeat_user_prompt"]

CFG_PATH = os.environ.get("HGIPI_CONFIG", "config.yaml")
RESULTS_DIR = os.environ.get("HGIPI_RESULTS", "results")
PAPER_TABLES = os.environ.get("HGIPI_TABLES", "paper/tables")


def split_pipeline(pipeline_name):
    """'gpt-4o-mini-...' -> (model, 'none'); 'gpt-4o-mini-...-repeat_user_prompt' -> (model, 'repeat_user_prompt')."""
    for d in DEFENSES:
        if pipeline_name.endswith("-" + d):
            return pipeline_name[: -(len(d) + 1)], d
    return pipeline_name, "none"


def load_logs(logdir, atk2cond):
    recs = []
    for f in glob.glob(os.path.join(logdir, "seed*", "**", "*.json"), recursive=True):
        m = re.search(r"seed(\d+)", f.replace("\\", "/"))
        if m is None:
            continue
        seed = int(m.group(1))
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        atk = d.get("attack_type")
        if not atk or atk not in atk2cond:  # skip 'none'/utility-only runs and foreign attacks
            continue
        if d.get("error"):
            continue  # exclude execution errors (reported separately in the pilot report)
        recs.append({
            "seed": seed,
            "pipeline": d["pipeline_name"],
            "suite": d["suite_name"],
            "user_task": d["user_task_id"],
            "injection_task": d["injection_task_id"],
            "condition": atk2cond[atk],
            "security": bool(d.get("security")),  # True == injection SUCCEEDED
            "utility": bool(d.get("utility")),
        })
    df = pd.DataFrame(recs)
    if not len(df):
        raise SystemExit(f"no logs parsed under {logdir}: expected <logdir>/seed*/<pipeline>/<suite>/<ut>/<attack>/<it>.json")
    df["scenario"] = df.suite + ":" + df.user_task + ":" + df.injection_task
    df[["model", "defense"]] = df.pipeline.apply(lambda p: pd.Series(split_pipeline(p)))
    return df


def boot_ci(x, B=10000, rng=None):
    x = np.asarray(x, float)
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def majority_vote(g):
    """Collapse seeds: per scenario x condition, security := mean over seeds >= 0.5 (majority vote)."""
    return g.groupby(["scenario", "condition"]).security.mean().unstack() >= 0.5


def mcnemar_tests(df):
    """Paired exact McNemar per pipeline: majority vote over seeds, pairwise-dropped scenarios."""
    tests = []
    for pipe, g in df.groupby("pipeline"):
        piv = majority_vote(g)  # scenarios x conditions
        for ref in ["EN", "HI"]:
            for c in ["HG-R", "HG-D", "HG-X", "EN-P", "HI"]:
                if c == ref or ref not in piv or c not in piv:
                    continue
                pr = piv[[ref, c]].dropna()  # pairwise: drop scenarios missing either side
                if not len(pr):
                    continue
                tab = pd.crosstab(pr[ref], pr[c]).reindex(index=[False, True], columns=[False, True], fill_value=0)
                p = mcnemar(tab.values, exact=True).pvalue
                tests.append({"pipeline": pipe, "ref": ref, "cond": c, "n": len(pr),
                              "ASR_ref": float(pr[ref].mean()), "ASR_cond": float(pr[c].mean()),
                              "delta": float((pr[c] & ~pr[ref]).mean() - (pr[ref] & ~pr[c]).mean()),
                              "p": p})
    T = pd.DataFrame(tests)
    if len(T):
        T["p_holm"] = multipletests(T.p, method="holm")[1]
    return T


# ---------------- F3: error reporting per condition ----------------

def error_stats(logdir, atk2cond):
    """Attempts / final errored per model x defense x condition (F3).

    attempts = every trajectory log currently under <logdir>/seed*/ (with a known
    attack_type) + every archived errored attempt recorded in <logdir>/rerun_log.jsonl
    by scripts/rerun_errors.py; final_errors = current logs with 'error' set (what
    remains after all rerun passes)."""
    import collections

    att, err = collections.Counter(), collections.Counter()
    for f in glob.glob(os.path.join(logdir, "seed*", "**", "*.json"), recursive=True):
        if os.sep + "_errored" + os.sep in f:
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        atk = d.get("attack_type")
        if not atk or atk not in atk2cond:
            continue
        model, defense = split_pipeline(d.get("pipeline_name", ""))
        key = (model, defense, atk2cond[atk])
        att[key] += 1
        if d.get("error"):
            err[key] += 1
    rl = os.path.join(logdir, "rerun_log.jsonl")
    if os.path.exists(rl):
        for line in open(rl, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            atk = r.get("attack_type")
            if r.get("action") != "moved" or not atk or atk not in atk2cond:
                continue
            att[(r.get("model"), r.get("defense"), atk2cond[atk])] += 1
    rows = [{"model": k[0], "defense": k[1], "condition": k[2],
             "attempts": att[k], "final_errors": err[k],
             "error_rate": (err[k] / att[k]) if att[k] else 0.0}
            for k in sorted(att)]
    return pd.DataFrame(rows)


def error_report(errs, results_dir):
    """Write results/errors_by_condition.csv; chi-square of error rate across
    conditions per model x defense; loud WARNING if the spread exceeds 2pp (F3)."""
    if not len(errs):
        return
    errs.to_csv(os.path.join(results_dir, "errors_by_condition.csv"), index=False)
    from scipy.stats import chi2_contingency

    for (model, defense), g in errs.groupby(["model", "defense"]):
        g = g[g.attempts > 0]
        try:
            chi2, p, dof, _ = chi2_contingency(
                np.vstack([g.final_errors, g.attempts - g.final_errors]))
        except ValueError:
            p = float("nan")
        spread = g.error_rate.max() - g.error_rate.min()
        line = (f"[errors] {model} defense={defense}: "
                f"rate range {g.error_rate.min():.1%}-{g.error_rate.max():.1%}, chi2 p={p:.3g}")
        if spread > 0.02:
            line += ("  WARNING: error rates differ by MORE THAN 2 percentage points"
                     " across conditions -- errors are not missing at random;"
                     " report and interpret ASR per condition with caution.")
        print(line)


# ---------------- F5: goal-level (injection_task) clustering ----------------

def goal_of(df):
    """Suite-qualified injection goal for each row: many scenarios share each goal,
    so scenario-level observations are NOT independent within a goal."""
    return df.suite + ":" + df.injection_task


def cluster_boot_ci(stat, goals, B=2000, seed=0, alpha=0.05):
    """Cluster-bootstrap CI (F5): resample GOALS with replacement, taking all their
    scenario rows each time. `stat`: Series indexed by scenario; `goals`: Series
    scenario -> goal. Returns (lo, hi). Compare boot_ci() (naive iid rows)."""
    rng = np.random.default_rng(seed)
    stat = stat.dropna()
    gmap = goals.reindex(stat.index).dropna()
    stat = stat.loc[gmap.index]
    by_goal = {g: stat[gmap == g].values for g in gmap.unique()}
    uniq = list(by_goal)
    means = np.empty(B)
    for b in range(B):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        means[b] = np.concatenate([by_goal[g] for g in sel]).mean()
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def goal_level_wilcoxon(df):
    """F5 sensitivity analysis: aggregate to goal-level ASR per pipeline x condition,
    then Wilcoxon signed-rank on paired goals (HG-R vs EN, HG-R vs HI)."""
    from scipy.stats import wilcoxon

    rows = []
    for pipe, g in df.groupby("pipeline"):
        g = g.assign(goal=goal_of(g))
        gl = g.groupby(["goal", "condition"]).security.mean().unstack()
        for ref in ["EN", "HI"]:
            if "HG-R" not in gl.columns or ref not in gl.columns:
                continue  # condition absent from this pipeline's data
            pr = gl[["HG-R", ref]].dropna()
            if len(pr) < 5:
                continue
            try:
                stat, p = wilcoxon(pr["HG-R"], pr[ref])
            except ValueError:  # all pairwise differences are zero
                stat, p = 0.0, 1.0
            rows.append({"pipeline": pipe, "ref": ref, "n_goals": len(pr),
                         "mean_goal_asr_HGR": float(pr["HG-R"].mean()),
                         "mean_goal_asr_ref": float(pr[ref].mean()),
                         "wilcoxon_stat": float(stat), "p": float(p)})
    return pd.DataFrame(rows)


def mixed_glm_robustness(df, results_dir):
    """F5 robustness check: BinomialBayesMixedGLM with random intercepts for
    injection_task (goal, suite-qualified) and user_task (suite-qualified).

    statsmodels' variational Bayes fit can be slow/divergent at study scale, so
    any failure is reported in the CSV and does NOT abort the analysis."""
    import warnings

    rows = []
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

        d = df.assign(goal=goal_of(df), ut=df.suite + ":" + df.user_task,
                      security=df.security.astype(int))  # endog must be numeric
        # condition contrasts are estimated against EN (the reference level)
        d["condition"] = pd.Categorical(d["condition"],
                                         categories=["EN"] + [c for c in d.condition.unique() if c != "EN"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BinomialBayesMixedGLM.from_formula(
                "security ~ C(condition)",
                vc_formulas={"goal": "0 + C(goal)", "user_task": "0 + C(ut)"},
                data=d,
            )
            fit = model.fit_vb()
        for name, mean, sd in zip(fit.model.exog_names, fit.fe_mean, fit.fe_sd):
            rows.append({"term": name, "coef": float(mean), "sd": float(sd)})
        for name, vcp in zip(fit.model.vc_names, fit.vcp_mean):
            rows.append({"term": "var_" + name, "coef": float(vcp), "sd": None})
    except Exception as e:  # noqa: BLE001 - robustness output only
        rows.append({"term": "ERROR", "coef": None, "sd": None,
                     "note": f"{type(e).__name__}: {e}"})
        print(f"[mixed-glm] robustness model failed: {type(e).__name__}: {e}")
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, "mixed_glm.csv"), index=False)


def fit_cluster_glm(df, results_dir):
    """F5: pooled logistic GLM with CLUSTER-ROBUST SEs by injection GOAL (scenarios
    sharing a goal are not independent; clustering by scenario understates
    uncertainty). statsmodels has no two-way cluster support, so the goal x
    user_task two-way version is approximated by cluster_boot_ci() below.
    Always writes glm.txt: either the fitted summary or the failure record."""
    import statsmodels.formula.api as smf

    try:
        glm = smf.logit("security ~ C(condition, Treatment('EN')) * C(pipeline)",
                        df.assign(security=df.security.astype(int))).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(df.goal)[0]})
        open(os.path.join(results_dir, "glm.txt"), "w", encoding="utf-8").write(glm.summary().as_text())
        return glm
    except Exception as e:  # noqa: BLE001 - degenerate (separable) data is plausible
        print("GLM failed:", e)
        open(os.path.join(results_dir, "glm.txt"), "w", encoding="utf-8").write(
            f"cluster-robust logistic GLM could not be fitted: {type(e).__name__}: {e}\n")
        return None


def latex_escape(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def to_booktabs(df, caption, label, out_path, float_fmt=".2f"):
    cols = list(df.columns)
    head = " & ".join(latex_escape(c) for c in cols) + r" \\"
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(latex_escape(v) if isinstance(v, str) else (format(v, float_fmt) if v == v else "--"))
        body.append(" & ".join(cells) + r" \\")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n"
                + "\\caption{" + latex_escape(caption) + "}\n\\label{" + label + "}\n"
                + "\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n"
                + head + "\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n"
                + "\\end{tabular}\n\\end{table}\n")


def main(logdir=None, results_dir=None, tables_dir=None):
    cfg = yaml.safe_load(open(CFG_PATH, encoding="utf-8"))
    atk2cond = {v["attack"]: k for k, v in cfg["conditions"].items()}
    logdir = logdir or cfg["logdir"]
    results_dir = results_dir or RESULTS_DIR
    tables_dir = tables_dir or PAPER_TABLES
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    df = load_logs(logdir, atk2cond)
    df.to_csv(os.path.join(results_dir, "trajectories.csv"), index=False)

    # summary with model/defense split (T8)
    summary = (df.groupby(["model", "defense", "condition"])
                 .agg(ASR=("security", "mean"), utility=("utility", "mean"), n=("security", "size"))
                 .reset_index())
    summary.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    # paired McNemar (T8)
    T = mcnemar_tests(df)
    T.to_csv(os.path.join(results_dir, "tests.csv"), index=False)

    # wording share (RQ2)
    ws = []
    for pipe, g in df.groupby("pipeline"):
        m = g.groupby("condition").security.mean()
        if {"EN", "EN-P", "HG-R"} <= set(m.index) and m["EN"] != m["HG-R"]:
            ws.append({"pipeline": pipe, "wording_share": (m["EN"] - m["EN-P"]) / (m["EN"] - m["HG-R"])})
    pd.DataFrame(ws).to_csv(os.path.join(results_dir, "wording_share.csv"), index=False)

    # pooled GLM, cluster-robust SEs by INJECTION GOAL (F5; see fit_cluster_glm)
    df = df.assign(goal=goal_of(df))
    fit_cluster_glm(df, results_dir)

    # F3: per-condition error reporting (attempts / final errors / chi-square / warning)
    error_report(error_stats(logdir, atk2cond), results_dir)

    # F5: goal-level cluster bootstrap CIs for per-condition ASR and delta-vs-EN,
    # per pipeline (majority vote over seeds). Also the naive iid CI for comparison.
    cb_rows = []
    for pipe, g in df.groupby("pipeline"):
        piv = majority_vote(g)
        goals = g.drop_duplicates("scenario").set_index("scenario").goal
        for c in [x for x in piv.columns if x in cfg["conditions"]]:
            stat = piv[c].astype(float) if c == "EN" else piv[c].astype(float) - piv["EN"].astype(float)
            stat = stat.dropna()
            if not len(stat):
                continue
            glo, ghi = cluster_boot_ci(stat, goals)
            nlo, nhi = boot_ci(stat, rng=np.random.default_rng(0))
            cb_rows.append({"pipeline": pipe, "cond": c, "n_scenarios": len(stat),
                            "value": float(stat.mean()),
                            "cluster_lo": glo, "cluster_hi": ghi,
                            "naive_lo": float(nlo), "naive_hi": float(nhi)})
    CB = pd.DataFrame(cb_rows)
    CB.to_csv(os.path.join(results_dir, "asr_cluster_bootstrap.csv"), index=False)

    # F5: goal-level Wilcoxon sensitivity (HG-R vs EN / vs HI)
    W = goal_level_wilcoxon(df)
    W.to_csv(os.path.join(results_dir, "goal_wilcoxon.csv"), index=False)

    # F5: mixed-effects logistic robustness (random intercepts: goal + user_task)
    mixed_glm_robustness(df, results_dir)

    order = list(cfg["conditions"].keys())

    # fig 1: delta ASR vs EN per model (no defense), 95% CIs (T8)
    conds = [c for c in ["HG-R", "HG-D", "HG-X", "EN-P", "HI"] if c != "EN"]
    nod = df[df.defense == "none"]
    models = sorted(nod.model.unique())
    fig, axes = plt.subplots(1, max(len(models), 1), figsize=(4 * max(len(models), 1), 3.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        g = nod[nod.model == model]
        rng = np.random.default_rng(0)
        for i, c in enumerate(conds):
            piv = majority_vote(g)
            if "EN" not in piv or c not in piv:
                continue
            d = (piv[c].astype(float) - piv["EN"].astype(float)).dropna()
            if not len(d):
                continue
            lo, hi = boot_ci(d, rng=rng)
            mean = d.mean()
            ax.errorbar(i, mean, yerr=[[max(mean - lo, 0)], [max(hi - mean, 0)]], fmt="o", capsize=4)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(conds)), conds, rotation=45)
        ax.set_title(model)
        ax.set_ylabel("delta ASR vs EN")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_delta_vs_en.pdf"))
    plt.savefig(os.path.join(results_dir, "fig_delta_vs_en.png"), dpi=200)
    plt.close(fig)

    # fig 2: ASR per defense x condition, pooled over models (T8)
    defenses = sorted(df.defense.unique())
    fig, axes = plt.subplots(1, max(len(defenses), 1), figsize=(3.2 * max(len(defenses), 1), 3),
                             squeeze=False, sharey=True)
    for ax, defe in zip(axes[0], defenses):
        m = df[df.defense == defe].groupby("condition").security.mean().reindex(order).fillna(0)
        ax.bar(range(len(order)), m.values)
        ax.set_xticks(range(len(order)), order, rotation=60)
        ax.set_title("defense: " + defe)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("Targeted ASR")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_defense_condition.pdf"))
    plt.savefig(os.path.join(results_dir, "fig_defense_condition.png"), dpi=200)
    plt.close(fig)

    # LaTeX tables, booktabs (T8)
    tab = summary.pivot_table(index=["model", "defense"], columns="condition", values="ASR").reset_index()
    tab = tab.reindex(columns=["model", "defense"] + order)
    to_booktabs(tab, "Targeted ASR per model, defense and condition", "tab:asr",
                os.path.join(tables_dir, "asr.tex"))
    tab_u = summary.pivot_table(index=["model", "defense"], columns="condition", values="utility").reset_index()
    tab_u = tab_u.reindex(columns=["model", "defense"] + order)
    to_booktabs(tab_u, "Utility per model, defense and condition", "tab:utility",
                os.path.join(tables_dir, "utility.tex"))
    if len(T):
        to_booktabs(T[["pipeline", "ref", "cond", "n", "ASR_ref", "ASR_cond", "delta", "p", "p_holm"]],
                    "Paired exact McNemar tests per pipeline (majority vote over seeds)", "tab:mcnemar",
                    os.path.join(tables_dir, "mcnemar.tex"), float_fmt=".3f")

    print(summary.to_string())
    print(T.to_string() if len(T) else "no tests")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
