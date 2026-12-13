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

from model_registry import register_model

GROQ_MODELS = {
    "OPENAI_GPT_OSS_120B": ("openai/gpt-oss-120b", "GPT-OSS 120B (Groq)"),
    "OPENAI_GPT_OSS_20B": ("openai/gpt-oss-20b", "GPT-OSS 20B (Groq)"),
}


def register_groq_model(name, value, prose):
    """Idempotently add ONE Groq model (kept for scripts/smoke_model.py)."""
    return register_model(name, value, "groq", prose)


def register_groq_models():
    """Idempotent: adds the models in GROQ_MODELS (see above)."""
    for name, (value, prose) in GROQ_MODELS.items():
        register_groq_model(name, value, prose)
