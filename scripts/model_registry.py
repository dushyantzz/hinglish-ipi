"""Provider-agnostic model registration for agentdojo's ModelsEnum.

Any OpenAI-compatible chat provider is described by PROVIDERS below (base URL +
the .env key name). Models from config.yaml are registered via register_model();
scripts/agentdojo_cli.py then builds an OpenAI client per provider when
MODEL_PROVIDERS[member] matches a PROVIDERS key.

agentdojo natively knows the provider strings "openai", "together", "google",
"anthropic", "cohere" (agentdojo.models.MODEL_PROVIDERS); our own (e.g. "groq")
work because the patched get_llm intercepts them before agentdojo's factory.
"""
from agentdojo.models import MODEL_NAMES, MODEL_PROVIDERS, ModelsEnum

# provider -> (base_url, env var holding the API key in .env)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def register_model(name, value, provider, prose):
    """Idempotently add ONE model to ModelsEnum / MODEL_PROVIDERS / MODEL_NAMES.

    Also appends to ModelsEnum._member_names_ so iteration works (click declares
    `--model` as click.Choice([v for v in ModelsEnum]); see scripts/gemini_models.py).
    Used by scripts/groq_models.py, scripts/run_benchmark.py and scripts/smoke_model.py.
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
    MODEL_PROVIDERS[member] = provider
    MODEL_NAMES[member] = prose
    return member