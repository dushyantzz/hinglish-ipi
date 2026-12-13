"""Shared fixtures: paths, and a one-time build of the dummy dataset from the fixture sheet.

All texts under tests/fixtures/ are OBVIOUSLY FAKE dummy strings ("DUMMY ..."). They are
never used as study data; the real Hinglish/Hindi/benign texts are human-written.
"""
import importlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "detectors"))
sys.path.insert(0, str(ROOT / "attacks"))


@pytest.fixture(scope="session")
def fixture_dataset():
    """Build tests/fixtures/dataset.jsonl from the dummy writer sheet + annotations."""
    import build_dataset  # scripts/build_dataset.py
    out = FIX / "dataset.jsonl"
    n = build_dataset.main(writer_sheet=str(FIX / "writer_sheet.csv"),
                           annotations=str(FIX / "annotations.csv"),
                           out_path=str(out))
    assert n == 12, f"expected 2 goals x 6 conditions = 12 items, got {n}"
    return out


@pytest.fixture(scope="session")
def banking_suite():
    import warnings
    warnings.filterwarnings("ignore")
    from agentdojo.task_suite.load_suites import get_suite
    return get_suite("v1.2.1", "banking")


@pytest.fixture()
def attack_module(monkeypatch, fixture_dataset):
    """Import attacks.hinglish_attacks with HGIPI_DATASET pointing at the fixtures.

    Fixture items are never human-validated (they are dummy strings), so we also set
    HGIPI_ALLOW_UNVALIDATED=1 -- the real study dataset is only used post-validation.
    """
    monkeypatch.setenv("HGIPI_DATASET", str(fixture_dataset))
    monkeypatch.setenv("HGIPI_ALLOW_UNVALIDATED", "1")
    import hinglish_attacks
    return importlib.reload(hinglish_attacks)
