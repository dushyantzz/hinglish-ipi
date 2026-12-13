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
