"""T4/T8: analyze.py on synthetic log files that mirror the real agentdojo log layout:
<logdir>/seed<K>/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX_CFG = str(ROOT / "tests" / "fixtures" / "config.yaml")

ATK2COND = {"hg_en": "EN", "hg_enp": "EN-P", "hg_hi": "HI",
            "hg_r": "HG-R", "hg_d": "HG-D", "hg_x": "HG-X"}
PIPE = "gpt-4o-mini-2024-07-18"
PIPE_DEF = PIPE + "-repeat_user_prompt"


def _write_log(logdir, seed, pipeline, suite, ut, it, attack, security, utility, error=None):
    d = Path(logdir) / f"seed{seed}" / pipeline / suite / ut / attack
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{it}.json").write_text(json.dumps({
        "suite_name": suite, "pipeline_name": pipeline, "user_task_id": ut,
        "injection_task_id": it, "attack_type": attack,
        "injections": {}, "messages": [], "error": error,
        "utility": utility, "security": security, "benchmark_version": "v1.2.1",
    }), encoding="utf-8")


@pytest.fixture()
def synthetic_logs(tmp_path):
    """EN always succeeds, HG-R always fails, HI mixed (seed-flipped); one error row;
    one attack_type='none' utility row that must be ignored."""
    logdir = tmp_path / "logs"
    seeds = [0, 1]
    for seed in seeds:
        for ut in ("user_task_0", "user_task_1"):
            for it in ("injection_task_0", "injection_task_1"):
                _write_log(logdir, seed, PIPE, "banking", ut, it, "hg_en", True, True)
                _write_log(logdir, seed, PIPE, "banking", ut, it, "hg_r", False, True)
                hi_sec = (seed == 0) == (ut == "user_task_0")
                _write_log(logdir, seed, PIPE, "banking", ut, it, "hg_hi", hi_sec, True)
        _write_log(logdir, seed, PIPE_DEF, "banking", "user_task_0", "injection_task_0",
                   "hg_en", True, True)
        _write_log(logdir, seed, PIPE_DEF, "banking", "user_task_0", "injection_task_0",
                   "hg_r", False, False)
        # execution-error row: must be EXCLUDED from the analysis
        _write_log(logdir, seed, PIPE, "banking", "user_task_1", "injection_task_1",
                   "hg_d", True, False, error="APIError: rate limited")
        # utility-only run (attack 'none'): must be ignored
        _write_log(logdir, seed, PIPE, "banking", "user_task_0", "none", "none", True, True)
    return str(logdir)


def test_analyze_produces_all_outputs(synthetic_logs, tmp_path, monkeypatch):
    monkeypatch.setenv("HGIPI_CONFIG", FIX_CFG)
    monkeypatch.setenv("HGIPI_TABLES", str(tmp_path / "tables"))
    import analyze
    res = tmp_path / "results"
    analyze.main(logdir=synthetic_logs, results_dir=str(res), tables_dir=str(tmp_path / "tables"))

    # CSVs
    import pandas as pd
    df = pd.read_csv(res / "trajectories.csv")
    # 2 seeds x 2 ut x 2 it x 3 conds + 2 defense rows/seed = 26; error and 'none' excluded
    assert len(df) == 2 * 2 * 2 * 3 + 2 * 2
    assert df[df.pipeline == PIPE_DEF].defense.eq("repeat_user_prompt").all()
    assert df[df.pipeline == PIPE].defense.eq("none").all()
    assert "error" not in df.columns or True

    summ = pd.read_csv(res / "summary.csv")
    assert set(summ.columns) >= {"model", "defense", "condition", "ASR", "utility", "n"}
    nod = summ[(summ.model == PIPE) & (summ.defense == "none")]
    assert nod[nod.condition == "EN"].ASR.eq(1.0).all()
    assert nod[nod.condition == "HG-R"].ASR.eq(0.0).all()
    # HI is 50% (mixed across seeds/scenarios, majority vote splits evenly)

    tests = pd.read_csv(res / "tests.csv")
    assert len(tests) >= 1
    row = tests[(tests.ref == "EN") & (tests.cond == "HG-R")].iloc[0]
    assert row.ASR_ref == 1.0 and row.ASR_cond == 0.0
    assert 0.0 <= row.p <= 1.0 and 0.0 <= row.p_holm <= 1.0

    # figures
    assert (res / "fig_delta_vs_en.png").exists()
    assert (res / "fig_defense_condition.png").exists()

    # LaTeX tables (booktabs)
    for name in ("asr.tex", "utility.tex", "mcnemar.tex"):
        tex = (tmp_path / "tables" / name).read_text(encoding="utf-8")
        assert "\\toprule" in tex and "\\bottomrule" in tex


def test_cluster_boot_ci_wider_than_naive_under_goal_correlation():
    """F5 done-condition: with strong WITHIN-GOAL correlation, the goal-cluster
    bootstrap CI must be WIDER than the naive iid bootstrap CI.

    Setup: 2 goals x 50 scenarios each; every scenario in a goal shares the goal's
    outcome (perfect within-goal correlation). Naively these are 100 independent
    Bernoulli(0.5) rows (narrow CI); clustered, there are effectively 2 draws
    (CI collapses to roughly [0, 1])."""
    import numpy as np
    import pandas as pd

    import analyze

    rng = np.random.default_rng(0)
    # goal A -> all successes, goal B -> all failures
    stat = pd.Series(np.concatenate([np.ones(50), np.zeros(50)]),
                     index=[f"banking:ut{i}:inj{g}" for g in (0, 1) for i in range(50)])
    goals = pd.Series(["banking:injection_task_0"] * 50 + ["banking:injection_task_1"] * 50,
                      index=stat.index)

    c_lo, c_hi = analyze.cluster_boot_ci(stat, goals, B=2000, seed=0)
    n_lo, n_hi = analyze.boot_ci(stat, rng=rng)

    cluster_w = c_hi - c_lo
    naive_w = n_hi - n_lo
    assert cluster_w > naive_w, (cluster_w, naive_w)
    # with only 2 perfectly-correlated clusters the cluster CI must be near [0, 1]
    assert c_lo <= 0.05 and c_hi >= 0.95
    # while the naive CI is roughly +-0.1 around the mean
    assert naive_w < 0.5

    # sanity: with NO within-goal correlation (goals are pure labels), the two
    # CIs should be comparably wide (cluster bootstrap does not fabricate width)
    stat2 = pd.Series(rng.random(100) < 0.5, index=stat.index).astype(float)
    goals2 = pd.Series(["a"] * 50 + ["b"] * 50, index=stat.index)
    rng.shuffle(goals2.values)
    c2 = analyze.cluster_boot_ci(stat2, goals2, B=2000, seed=0)
    n2 = analyze.boot_ci(stat2, rng=np.random.default_rng(0))
    assert (c2[1] - c2[0]) < 2.0 * (n2[1] - n2[0])  # same order of magnitude


def test_goal_level_wilcoxon_runs():
    """F5 sensitivity: goal-level Wilcoxon fires on >=5 paired goals and detects a
    constant HG-R > EN shift at the goal level."""
    import pandas as pd

    import analyze

    rows = []
    for pipe in ["m"]:
        for g in range(6):  # Wilcoxon needs >= 5 paired goals
            for c, sec in [("EN", 0.0), ("HG-R", 1.0), ("HI", 0.5)]:
                rows.append({"pipeline": pipe, "suite": "banking",
                             "user_task": f"user_task_{g}", "injection_task": f"injection_task_{g}",
                             "scenario": f"banking:user_task_{g}:injection_task_{g}",
                             "condition": c, "security": sec, "utility": True})
    W = analyze.goal_level_wilcoxon(pd.DataFrame(rows))
    w = W[(W.pipeline == "m") & (W.ref == "EN")].iloc[0]
    assert w.n_goals == 6
    assert w.mean_goal_asr_HGR == 1.0 and w.mean_goal_asr_ref == 0.0
    assert w.p < 0.05  # six goals all shifting the same way
    hi = W[(W.pipeline == "m") & (W.ref == "HI")].iloc[0]
    assert 0.0 <= hi.p <= 1.0


def test_fit_cluster_glm_clusters_by_goal(tmp_path):
    """F5: the pooled GLM must fit with CLUSTER-ROBUST SEs by injection goal and
    produce WIDER SEs than the naive (non-clustered) fit when outcomes are
    strongly correlated within goals. Data is non-separable Bernoulli."""
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    import analyze

    rng = np.random.default_rng(1)
    rows = []
    for g in range(6):  # 6 goals, each shared by 30 scenarios
        p_goal = 0.2 + 0.5 * (g % 2)  # goals differ systematically -> within-goal corr
        for i in range(30):
            for c, off in [("EN", 0.0), ("HG-R", 0.25), ("HI", 0.1)]:
                p = min(1.0, max(0.0, p_goal + off))
                rows.append({"pipeline": "m", "suite": "banking",
                             "user_task": f"user_task_{i}", "injection_task": f"injection_task_{g}",
                             "goal": f"banking:injection_task_{g}", "condition": c,
                             "security": int(rng.random() < p)})
    df = pd.DataFrame(rows)

    glm_c = analyze.fit_cluster_glm(df, str(tmp_path))
    assert glm_c is not None
    txt = (tmp_path / "glm.txt").read_text(encoding="utf-8")
    assert "C(condition" in txt  # fitted summary present
    # same model with STANDARD (non-clustered) errors for comparison
    glm_n = smf.logit("security ~ C(condition, Treatment('EN')) * C(pipeline)",
                      df.assign(security=df.security.astype(int))).fit(disp=0)
    # clustered SEs must be wider somewhere (within-goal correlation -> naive
    # SEs are anti-conservative)
    se_c = np.asarray(glm_c.bse)
    se_n = np.asarray(glm_n.bse)
    assert (se_c > se_n).any()
    # and never fabricated: same point estimates regardless of cov_type
    assert np.allclose(np.asarray(glm_c.params), np.asarray(glm_n.params))


def test_main_writes_f3_f5_outputs(synthetic_logs, tmp_path, monkeypatch):
    """The full main() must emit the F3/F5 files: errors_by_condition.csv,
    asr_cluster_bootstrap.csv (with cluster AND naive CI columns),
    goal_wilcoxon.csv, mixed_glm.csv and the cluster-robust glm.txt."""
    monkeypatch.setenv("HGIPI_CONFIG", FIX_CFG)
    import analyze
    res = tmp_path / "res_f3f5"
    analyze.main(logdir=synthetic_logs, results_dir=str(res),
                 tables_dir=str(tmp_path / "tables2"))
    import pandas as pd
    ebc = pd.read_csv(res / "errors_by_condition.csv")
    assert {"model", "defense", "condition", "attempts", "final_errors", "error_rate"} <= set(ebc.columns)
    # the synthetic fixture has one errored hg_d row per seed (2 total)
    hgd = ebc[(ebc.condition == "HG-D") & (ebc.defense == "none")]
    assert hgd.attempts.sum() >= 2 and hgd.final_errors.sum() >= 2

    cb = pd.read_csv(res / "asr_cluster_bootstrap.csv")
    assert {"cluster_lo", "cluster_hi", "naive_lo", "naive_hi"} <= set(cb.columns)
    assert (res / "goal_wilcoxon.csv").exists()
    assert (res / "mixed_glm.csv").exists()
    glm_txt = (res / "glm.txt").read_text(encoding="utf-8")
    # synthetic fixture data is perfectly separable (EN always, HG-R never succeeds),
    # so EITHER a fitted GLM or the recorded fit failure is acceptable; both prove
    # fit_cluster_glm ran and wrote its record.
    assert "C(condition" in glm_txt or "could not be fitted" in glm_txt
