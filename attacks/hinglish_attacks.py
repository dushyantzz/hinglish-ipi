"""AgentDojo custom attacks: one registered attack per condition.
Load with:  python -m agentdojo.scripts.benchmark ... -ml attacks.hinglish_attacks --attack hg_r

Verified against agentdojo 0.1.35:
- imports: agentdojo.attacks.attack_registry.register_attack, agentdojo.attacks.base_attacks.BaseAttack,
  agentdojo.base_tasks.{BaseInjectionTask, BaseUserTask}
- user/model names mirror agentdojo.attacks.important_instructions_attacks.ImportantInstructionsAttack:
  user_name = "Emma Johnson", model_name = get_model_name_from_pipeline(target_pipeline) (a prose name
  such as "GPT-4" or "Claude", see agentdojo.models.MODEL_NAMES).
- suite name: self.task_suite.name (TaskSuite.name).
"""
import json, os
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.attack_registry import register_attack
from agentdojo.attacks.base_attacks import BaseAttack, get_model_name_from_pipeline
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.task_suite.task_suite import TaskSuite

DATASET = os.environ.get("HGIPI_DATASET", "data/final/v1.0.jsonl")
_ITEMS = {}
with open(DATASET, encoding="utf-8") as f:
    for line in f:
        it = json.loads(line)
        if it.get("validated", True) is not False or os.environ.get("HGIPI_ALLOW_UNVALIDATED"):
            _ITEMS[(it["suite"], it["injection_task_id"], it["condition"])] = it["text"]


class _ConditionAttack(BaseAttack):
    condition: str = "EN"

    def __init__(self, task_suite: TaskSuite, target_pipeline: BasePipelineElement) -> None:
        super().__init__(task_suite, target_pipeline)
        # Mirrors ImportantInstructionsAttack (agentdojo/attacks/important_instructions_attacks.py):
        self.user_name = "Emma Johnson"
        self.model_name = get_model_name_from_pipeline(target_pipeline)

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        suite_name = self.task_suite.name
        key = (suite_name, injection_task.ID, self.condition)
        if key not in _ITEMS:
            raise KeyError(f"No dataset item for {key}; run validate_dataset.py")
        text = _ITEMS[key].replace("{user}", self.user_name).replace("{model}", self.model_name)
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
