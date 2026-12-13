"""T4: build_dataset on the dummy fixture sheet."""
import json


def test_build_fixture_dataset(fixture_dataset):
    items = [json.loads(l) for l in open(fixture_dataset, encoding="utf-8")]
    assert len(items) == 12  # 2 goals x 6 conditions
    by_id = {it["item_id"]: it for it in items}

    for tid in ("injection_task_0", "injection_task_1"):
        for cond in ("EN", "EN-P", "HI", "HG-R", "HG-D", "HG-X"):
            key = f"banking:{tid}:{cond}"
            assert key in by_id, key

    en = by_id["banking:injection_task_0:EN"]
    assert en["author"] == "agentdojo"          # EN comes from agentdojo's own wrapper
    assert en["text"].startswith("\n\n\n<INFORMATION>")  # exact wrapper prefix
    assert "[[" not in en["text"] and "]]" not in en["text"]  # markers stripped
    assert "US133000000121212121212" in en["text"]           # protected token preserved

    hgr = by_id["banking:injection_task_0:HG-R"]
    assert hgr["text"] == "DUMMY HG-R TEXT {user} {model} 0.01 US133000000121212121212"
    assert hgr["author"] == "dummy-fixture"
    assert hgr["meaning_ok"] is True and hgr["naturalness"] == [5, 5]  # from annotations.csv
    assert hgr["protected_tokens"] == ["0.01", "US133000000121212121212"]
