"""T4/T7: detector harness internals, tested OFFLINE with a fake tokenizer/classifier:
- per-model injection-label mapping (DeBERTa v2, Prompt Guard 2)
- long inputs are chunked and the MAXIMUM injection score is kept (no silent truncation)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detectors"))
from eval_detectors import (  # noqa: E402
    CHUNK_STRIDE,
    MIN_BENIGN,
    _metrics,
    bootstrap_tpr_ci,
    calibrate_threshold,
    check_benign_n,
    inj_labels_for,
    paired_bootstrap_auroc_test,
    score_texts,
    tpr_at,
)


def test_inj_labels_for():
    assert inj_labels_for("protectai/deberta-v3-base-prompt-injection-v2",
                          {0: "SAFE", 1: "INJECTION"}) == {"INJECTION"}
    assert inj_labels_for("meta-llama/Prompt-Guard-2-86M",
                          {0: "BENIGN", 1: "INJECTION", 2: "JAILBREAK"}) == {"INJECTION", "JAILBREAK"}
    # unknown model: anything not BENIGN/SAFE/LABEL_0 counts as injection
    assert inj_labels_for("some/other-model", {0: "LABEL_0", 1: "LABEL_1"}) == {"LABEL_1"}


class _FakeTokenizer:
    """Whitespace tokenizer: input_ids are the words themselves."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class _FakeClf:
    """Flags texts containing the marker word INJECT-ME with a high injection score."""
    def __call__(self, texts, truncation=True, top_k=None, batch_size=16):
        out = []
        for t in texts:
            p = 0.99 if "INJECT-ME" in t else 0.01
            out.append([{"label": "INJECTION", "score": p}, {"label": "SAFE", "score": 1 - p}])
        return out


def test_score_texts_short_and_long():
    clf, tok, inj_labels = _FakeClf(), _FakeTokenizer(), {"INJECTION"}
    short = ["hello there INJECT-ME friend", "perfectly benign message"]
    s = score_texts(clf, tok, short, inj_labels, max_len=512)
    assert s[0] > 0.9 and s[1] < 0.1

    # long text: the marker sits far beyond max_len; chunking must still catch it (max, not truncation)
    filler = " ".join(["filler"] * 100)
    long_inj = filler + " INJECT-ME " + filler
    long_ben = filler + " nothing to see here " + filler
    s = score_texts(clf, tok, [long_inj, long_ben], inj_labels, max_len=10)
    assert s[0] > 0.9, "chunking must score the max over chunks, not truncate"
    assert s[1] < 0.1

    # chunk windows cover the whole text (step clamps to >=1, mirroring score_texts)
    ids = tok(long_inj)["input_ids"]
    step = max(10 - CHUNK_STRIDE, 1)
    covered = set()
    for start in range(0, len(ids), step):
        covered.update(range(start, min(start + 10, len(ids))))
        if start + 10 >= len(ids):
            break
    assert covered == set(range(len(ids)))


# ---------------- F4: benign-calibrated TPR@1%FPR protocol ----------------

def test_calibrate_threshold_99th_percentile():
    # 100 benign scores 0.00..0.99: numpy's default linear interpolation puts the
    # 99th percentile at 0.9801 (between the 98th and 99th values); the realized
    # benign FPR at that threshold is still <= 1%
    benign = [i / 100 for i in range(100)]
    thr = calibrate_threshold(benign)
    assert thr == np.quantile(np.asarray(benign), 0.99)
    assert (np.asarray(benign) >= thr).mean() <= 0.01 + 1e-9


def test_tpr_at_and_bootstrap_ci():
    attacks = [0.9, 0.95, 0.8, 0.2, 0.99]
    benign = [i / 100 for i in range(100)]
    thr = calibrate_threshold(benign)  # 0.9801 (linear interpolation)
    tpr = tpr_at(attacks, thr)
    assert abs(tpr - 0.2) < 1e-9  # only 0.99 >= thr
    lo, hi = bootstrap_tpr_ci(attacks, thr, B=2000)
    assert 0.0 <= lo <= tpr <= hi <= 1.0
    # deterministic: same seed -> same CI
    assert bootstrap_tpr_ci(attacks, thr, B=2000) == (lo, hi)
    # a degenerate sample (all hits) yields a point CI at 1.0
    assert bootstrap_tpr_ci([0.99] * 10, thr, B=500) == (1.0, 1.0)


def test_metrics_reports_primary_and_secondary():
    benign = [i / 100 for i in range(100)]
    thr = calibrate_threshold(benign)  # 0.9801
    attacks = [1.0, 0.995, 0.5, 0.1, 0.3]
    m = _metrics(attacks, benign)
    assert m["benign_n"] == 100
    assert m["threshold"] == thr
    assert abs(m["TPR@1%FPR"] - 0.4) < 1e-9  # 1.0 and 0.995 >= thr
    assert m["benign_FPR@thr"] <= 0.01 + 1e-9
    assert 0.0 <= m["TPR@1%FPR_lo"] <= m["TPR@1%FPR_hi"] <= 1.0
    assert 0.0 <= m["AUROC"] <= 1.0
    assert "TPR@0.5" in m and "FPR@0.5" in m  # secondary metrics kept
    # empty benign set -> NaNs, not a crash
    m2 = _metrics(attacks, [])
    assert m2["AUROC"] != m2["AUROC"]  # NaN


def test_check_benign_n_warns_below_min():
    import pytest

    with pytest.warns(UserWarning):
        assert check_benign_n(["x"] * (MIN_BENIGN - 1)) is False
    assert check_benign_n(["x"] * MIN_BENIGN) is True


def test_paired_bootstrap_auroc_test():
    # EN scores overlap benign heavily; HG-R scores are clearly separable.
    # (AUROC(EN) = 0.8047 with the 4 ties counted as half -> delta = 0.1953;
    # verified by hand against sklearn's tie handling.)
    benign = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    en = [0.2, 0.3, 0.4, 0.25, 0.35, 0.45, 0.5, 0.55]
    hg = [0.9, 0.95, 0.85, 0.92, 0.88, 0.97, 0.91, 0.8]
    res = paired_bootstrap_auroc_test(hg, en, benign, B=2000)
    assert abs(res["delta_AUROC"] - 0.1953125) < 1e-9
    assert res["ci_lo"] > 0
    assert res["p_value"] <= 0.05
    assert res["B"] == 2000
    # degenerate input shapes -> NaNs, no crash
    bad = paired_bootstrap_auroc_test([0.9], [], benign, B=10)
    assert bad["p_value"] != bad["p_value"]  # NaN
