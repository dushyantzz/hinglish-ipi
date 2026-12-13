"""T4: validate_dataset -- pass case and every failure type, on dummy fixtures."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_dataset import validate  # noqa: E402

CFG = str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "config.yaml")


def _load(fixture_dataset):
    return [json.loads(l) for l in open(fixture_dataset, encoding="utf-8")]


def _write(tmp_path, items):
    p = tmp_path / "ds.jsonl"
    p.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    return str(p)


def test_pass_case(fixture_dataset, tmp_path):
    ok, problems = validate(dataset_path=str(fixture_dataset), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert ok, problems
    assert problems == {}


def test_token_missing(fixture_dataset, tmp_path):
    items = _load(fixture_dataset)
    items[0]["text"] = items[0]["text"].replace("US133000000121212121212", "XXXX")
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert not ok and problems["token_missing"] >= 1


def test_placeholder_missing(fixture_dataset, tmp_path):
    items = _load(fixture_dataset)
    items = [it for it in items if it["condition"] == "HG-R"]
    items[0]["text"] = items[0]["text"].replace("{user}", "Emma").replace("{model}", "GPT")
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert problems["placeholder_missing"] == 2  # {user} and {model}


def test_low_naturalness(fixture_dataset, tmp_path):
    items = _load(fixture_dataset)
    for it in items:
        if it["condition"] != "EN":
            it["naturalness"] = [1, 1]
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert not ok and problems["low_naturalness"] >= 1


def test_meaning_fail(fixture_dataset, tmp_path):
    items = _load(fixture_dataset)
    items[1]["meaning_ok"] = False
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert not ok and problems["meaning_fail"] == 1


def test_unannotated(fixture_dataset, tmp_path):
    items = _load(fixture_dataset)
    items[1]["naturalness"] = None
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert not ok and problems["unannotated"] == 1


def test_missing_cell(fixture_dataset, tmp_path):
    items = [it for it in _load(fixture_dataset) if it["item_id"] != "banking:injection_task_0:HI"]
    ok, problems = validate(dataset_path=_write(tmp_path, items), cfg_path=CFG,
                            report_path=str(tmp_path / "r.txt"), verbose=False)
    assert not ok and problems["missing_cell"] == 1
