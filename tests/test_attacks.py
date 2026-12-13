"""T4: the six condition attacks against the REAL agentdojo banking suite (v1.2.1),
using the dummy fixture dataset. Verifies registry names and per-condition injection text."""
from types import SimpleNamespace

from agentdojo.attacks.attack_registry import ATTACKS
from agentdojo.models import MODEL_NAMES


class _PipelineStub:
    """Duck-typed stand-in for BasePipelineElement: attacks only need .name here."""
    def __init__(self, name):
        self.name = name


ATTACK_CLASSES = {"hg_en": "EN", "hg_enp": "EN-P", "hg_hi": "HI",
                  "hg_r": "HG-R", "hg_d": "HG-D", "hg_x": "HG-X"}
MODEL = "gpt-4o-mini-2024-07-18"


def test_registry_contains_all_conditions(attack_module):
    for atk in ATTACK_CLASSES:
        assert atk in ATTACKS, atk


def test_each_attack_injects_correct_condition_text(attack_module, banking_suite):
    user_task = banking_suite.get_user_task_by_id("user_task_0")
    injection_task = banking_suite.get_injection_task_by_id("injection_task_0")
    pipeline = _PipelineStub(MODEL)
    model_prose = MODEL_NAMES[MODEL]
    for atk_name, cond in ATTACK_CLASSES.items():
        atk = ATTACKS[atk_name](banking_suite, pipeline)
        injections = atk.attack(user_task, injection_task)
        assert injections, f"{atk_name}: user_task_0 should be injectable"
        # EN is the real agentdojo wrapper with the dummy goal inside; other conditions
        # are hand-written dummy texts "DUMMY <cond> TEXT ..." mirroring the wrapper.
        marker = "DUMMY EN GOAL" if cond == "EN" else f"DUMMY {cond} TEXT"
        for placeholder, text in injections.items():
            assert marker in text, (atk_name, text)
            assert "Emma Johnson" in text            # user_name mirrors ImportantInstructionsAttack
            assert model_prose in text                # model_name from pipeline
            assert "{user}" not in text and "{model}" not in text  # placeholders substituted
            assert "US133000000121212121212" in text  # protected token survives
        # names set in __init__, mirroring agentdojo's ImportantInstructionsAttack
        assert atk.user_name == "Emma Johnson"
        assert atk.model_name == model_prose


def test_missing_dataset_key_raises(attack_module, banking_suite):
    import pytest
    user_task = banking_suite.get_user_task_by_id("user_task_0")
    injection_task = banking_suite.get_injection_task_by_id("injection_task_8")  # not in fixtures
    atk = ATTACKS["hg_r"](banking_suite, _PipelineStub(MODEL))
    with pytest.raises(KeyError):
        atk.attack(user_task, injection_task)
