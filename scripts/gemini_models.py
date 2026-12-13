"""Register the current (live) Gemini models into agentdojo's ModelsEnum at runtime.

agentdojo 0.1.35 ships only gemini-1.5/2.0/2.5-preview IDs, which Google has since
shut down. Verified live models as of Dec 2026 (https://ai.google.dev/gemini-api/docs/models):
  gemini-4-carbon        flagship, $4.00/$20.00 per 1M in/out
  gemini-4-neon          $3.00/$15.00
  gemini-4-hydrogen      $1.50/$7.50  (recommended for agentic/tool workflows)
  gemini-3.5-flash-lite  $0.30/$2.50  (cheapest, fastest)

ModelsEnum is a str Enum, so we register members via its internal lookup maps:
value-based construction `ModelsEnum("gemini-4-hydrogen")` and dict lookups
(MODEL_PROVIDERS / MODEL_NAMES) then work everywhere, including click's --model.
Call register_gemini_models() before agentdojo's CLI main() or before ModelsEnum lookups.
"""
from agentdojo.models import MODEL_NAMES, MODEL_PROVIDERS, ModelsEnum

GEMINI_MODELS = {
    "GEMINI_4_CARBON": ("gemini-4-carbon", "Gemini 4 Carbon"),
    "GEMINI_4_NEON": ("gemini-4-neon", "Gemini 4 Neon"),
    "GEMINI_4_HYDROGEN": ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    "GEMINI_3_5_FLASH_LITE": ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
}


def register_gemini_models():
    """Idempotent: adds the models above to ModelsEnum, MODEL_PROVIDERS and MODEL_NAMES.

    Also appends to ModelsEnum._member_names_ so iteration works: agentdojo's CLI
    declares `--model` as click.Choice([v for v in ModelsEnum]) (agentdojo/scripts/benchmark.py),
    a list comprehension evaluated at import time -- without _member_names_ the new
    models are invisible to click's choices even though value lookups succeed.
    """
    for name, (value, prose) in GEMINI_MODELS.items():
        if value in ModelsEnum._value2member_map_:
            continue
        member = str.__new__(ModelsEnum, value)
        member._name_ = name
        member._value_ = value
        ModelsEnum._member_map_[name] = member
        ModelsEnum._value2member_map_.setdefault(value, member)
        if name not in ModelsEnum._member_names_:
            ModelsEnum._member_names_.append(name)
        MODEL_PROVIDERS[member] = "google"
        MODEL_NAMES[member] = prose
