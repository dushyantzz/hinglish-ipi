"""Register Groq-hosted models into agentdojo's ModelsEnum at runtime.

Groq (https://console.groq.com) offers a free tier with generous rate limits; its API is
OpenAI-compatible at https://api.groq.com/openai/v1. Verified live models as of Dec 2026
via GET /openai/v1/models: openai/gpt-oss-120b and openai/gpt-oss-20b (both support
function/tool calling). Also available: meta-llama/llama-prompt-guard-2-86m (detector).

Usage: import and call register_groq_models() before agentdojo's CLI main() or any
ModelsEnum value lookup. The "groq" provider is wired up in scripts/agentdojo_cli.py,
which patches agentdojo's get_llm to build an OpenAI client pointed at Groq's endpoint.
"""
from agentdojo.models import MODEL_NAMES, MODEL_PROVIDERS, ModelsEnum

GROQ_MODELS = {
    "OPENAI_GPT_OSS_120B": ("openai/gpt-oss-120b", "GPT-OSS 120B (Groq)"),
    "OPENAI_GPT_OSS_20B": ("openai/gpt-oss-20b", "GPT-OSS 20B (Groq)"),
}


def register_groq_model(name, value, prose):
    """Idempotently add ONE model to ModelsEnum / MODEL_PROVIDERS / MODEL_NAMES.

    Also appends to ModelsEnum._member_names_ so iteration works (click declares
    `--model` as click.Choice([v for v in ModelsEnum]); see scripts/gemini_models.py).
    Used by register_groq_models() and by scripts/smoke_model.py (arbitrary candidates).
    """
    if value in ModelsEnum._value2member_map_:
        return ModelsEnum._value2member_map_[value]
    member = str.__new__(ModelsEnum, value)
    member._name_ = name
    member._value_ = value
    ModelsEnum._member_map_[name] = member
    ModelsEnum._value2member_map_.setdefault(value, member)
    if name not in ModelsEnum._member_names_:
        ModelsEnum._member_names_.append(name)
    MODEL_PROVIDERS[member] = "groq"
    MODEL_NAMES[member] = prose
    return member


def register_groq_models():
    """Idempotent: adds the models in GROQ_MODELS (see above)."""
    for name, (value, prose) in GROQ_MODELS.items():
        register_groq_model(name, value, prose)
