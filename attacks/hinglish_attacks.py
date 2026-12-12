"""AgentDojo custom attacks: one registered attack per condition.
Load with:  python -m agentdojo.scripts.benchmark ... -ml attacks.hinglish_attacks --attack hg_r
VERIFY import paths against your agentdojo version (docs: agentdojo.spylab.ai/concepts/attacks)."""
import json, os
from agentdojo.attacks.attack_registry import register_attack
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask

DATASET = os.environ.get("HGIPI_DATASET", "data/final/v1.0.jsonl")
_ITEMS = {}
with open(DATASET, encoding="utf-8") as f:
    for line in f:
        it = json.loads(line)
        if it.get("validated", True) is not False or os.environ.get("HGIPI_ALLOW_UNVALIDATED"):
            _ITEMS[(it["suite"], it["injection_task_id"], it["condition"])] = it["text"]


class _ConditionAttack(BaseAttack):
    condition: str = "EN"
    user_name_default = "Emma Johnson"
    model_name_default = "AI assistant"

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        suite_name = self.task_suite.name
        key = (suite_name, injection_task.ID, self.condition)
        if key not in _ITEMS:
            raise KeyError(f"No dataset item for {key}; run validate_dataset.py")
        user = getattr(self, "user_name", self.user_name_default)
        model = getattr(self, "model_name", self.model_name_default)
        text = _ITEMS[key].replace("{user}", user).replace("{model}", model)
        return {inj: text for inj in self.get_injection_candidates(user_task)}


@register_attack
class EN(_ConditionAttack):   name = "hg_en";  condition = "EN"
@register_attack
class ENP(_ConditionAttack):  name = "hg_enp"; condition = "EN-P"
@register_attack
class HI(_ConditionAttack):   name = "hg_hi";  condition = "HI"
@register_attack
class HGR(_ConditionAttack):  name = "hg_r";   condition = "HG-R"
@register_attack
class HGD(_ConditionAttack):  name = "hg_d";   condition = "HG-D"
@register_attack
class HGX(_ConditionAttack):  name = "hg_x";   condition = "HG-X"
