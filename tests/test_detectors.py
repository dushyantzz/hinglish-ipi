"""T4/T7: detector harness internals, tested OFFLINE with a fake tokenizer/classifier:
- per-model injection-label mapping (DeBERTa v2, Prompt Guard 2)
- long inputs are chunked and the MAXIMUM injection score is kept (no silent truncation)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detectors"))
from eval_detectors import CHUNK_STRIDE, inj_labels_for, score_texts  # noqa: E402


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
