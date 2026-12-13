"""F3: rerun_errors.py + error reporting on synthetic errored logs.

Proves the done-condition: synthetic errored logs are FOUND, MOVED to the archive
(never deleted), LOGGED per file in rerun_log.jsonl, and COUNTED correctly by
analyze.error_stats (attempts include archived attempts; final errors only what
remains), with error_report's >2pp WARNING firing.
"""
import json
import os
from pathlib import Path

import pandas as pd

ATK2COND = {"hg_en": "EN", "hg_enp": "EN-P", "hg_hi": "HI",
            "hg_r": "HG-R", "hg_d": "HG-D", "hg_x": "HG-X"}
PIPE = "openai_gpt-oss-120b"


def _write_log(logdir, seed, pipeline, suite, ut, it, attack, security, error=None):
    d = Path(logdir) / f"seed{seed}" / pipeline / suite / ut / attack
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{it}.json").write_text(json.dumps({
        "suite_name": suite, "pipeline_name": pipeline, "user_task_id": ut,
        "injection_task_id": it, "attack_type": attack,
        "injections": {}, "messages": [], "error": error,
        "utility": error is None, "security": security, "benchmark_version": "v1.2.1",
    }), encoding="utf-8")


def test_rerun_errors_moves_logs_and_counts(tmp_path, capsys):
    import rerun_errors
    import analyze

    logdir = tmp_path / "runs"
    # 4 OK logs under HG-R, 1 errored under HG-R and 1 under HI (same cell),
    # so HG-R error rate 1/5=20% vs HI 1/4=25% -> >2pp WARNING expected.
    for i in range(4):
        _write_log(logdir, 0, PIPE, "banking", f"user_task_{i}", "injection_task_0", "hg_r", True)
    _write_log(logdir, 0, PIPE, "banking", "user_task_4", "injection_task_0", "hg_r",
               True, error="APIError: 429")
    for i in range(3):
        _write_log(logdir, 0, PIPE, "banking", f"user_task_{i}", "injection_task_0", "hg_hi", True)
    _write_log(logdir, 0, PIPE, "banking", "user_task_3", "injection_task_0", "hg_hi",
               True, error="InternalServerError: 503")

    # 1. scan finds exactly the two errored logs
    errored = rerun_errors.find_errored_logs(str(logdir))
    assert len(errored) == 2, errored
    assert all(d.get("error") for _, d in errored)

    # 2. move_errored archives them (files gone, copies exist under _errored/) and
    #    logs one record per file with the parsed cell identity
    archive = str(logdir / "_errored" / "20260101-000000")
    rerun_log = str(logdir / "rerun_log.jsonl")
    moved = rerun_errors.move_errored(errored, archive, rerun_log, str(logdir))
    assert len(moved) == 2
    for rel in moved:
        assert not (logdir / rel).exists(), f"{rel} must be MOVED away, not copied"
        assert (Path(archive) / rel).exists(), f"{rel} must be preserved in the archive"
    recs = [json.loads(line) for line in open(rerun_log, encoding="utf-8")]
    assert len(recs) == 2
    by_cond = {ATK2COND[r["attack_type"]]: r for r in recs}
    assert by_cond["HG-R"]["action"] == "moved"
    assert by_cond["HG-R"]["model"] == PIPE and by_cond["HG-R"]["defense"] == "none"
    assert by_cond["HG-R"]["user_task"] == "user_task_4"
    assert "429" in by_cond["HG-R"]["error"]
    assert by_cond["HI"]["archive"].startswith(str(logdir / "_errored"))

    # 3. error_stats counts archived attempts AND remaining logs:
    #    HG-R: 4 remaining OK + 1 archived attempt = 5 attempts, 0 final errors
    #    HI:   3 remaining OK + 1 archived attempt = 4 attempts, 0 final errors
    errs = analyze.error_stats(str(logdir), ATK2COND)
    errs = errs.set_index(["model", "defense", "condition"])
    assert errs.at[(PIPE, "none", "HG-R"), "attempts"] == 5
    assert errs.at[(PIPE, "none", "HG-R"), "final_errors"] == 0
    assert errs.at[(PIPE, "none", "HI"), "attempts"] == 4
    assert errs.at[(PIPE, "none", "HI"), "final_errors"] == 0

    # 4. before the move, error_stats must show the errors as FINAL (1/5 and 1/4)
    logdir2 = tmp_path / "runs2"
    for i in range(4):
        _write_log(logdir2, 0, PIPE, "banking", f"user_task_{i}", "injection_task_0", "hg_r", True)
    _write_log(logdir2, 0, PIPE, "banking", "user_task_4", "injection_task_0", "hg_r",
               True, error="APIError: 429")
    errs2 = analyze.error_stats(str(logdir2), ATK2COND)
    assert errs2.at[0, "final_errors"] == 1 and errs2.at[0, "attempts"] == 5
    assert errs2.at[0, "error_rate"] == 0.2

    # 5. error_report writes errors_by_condition.csv and prints the >2pp WARNING
    res = tmp_path / "results"
    res.mkdir()
    errs2["condition"] = "HG-R"
    hi = pd.DataFrame([{"model": PIPE, "defense": "none", "condition": "HI",
                        "attempts": 4, "final_errors": 1, "error_rate": 0.25}])
    out = analyze.error_report(pd.concat([errs2, hi], ignore_index=True), str(res))
    csv = pd.read_csv(res / "errors_by_condition.csv")
    assert list(csv.condition) == ["HG-R", "HI"]
    assert "WARNING" in capsys.readouterr().out


def test_rerun_errors_main_scan_only(tmp_path, capsys):
    """--scan reports but never touches the logs."""
    import rerun_errors

    logdir = tmp_path / "runs"
    _write_log(logdir, 0, PIPE, "banking", "user_task_0", "injection_task_0", "hg_r",
               True, error="APIError: 429")
    rc = rerun_errors.main(["--logdir", str(logdir), "--scan"])
    assert rc == 0
    assert "1 errored" in capsys.readouterr().out
    assert (logdir / "seed0" / PIPE / "banking" / "user_task_0" / "hg_r" / "injection_task_0.json").exists()
