"""AgentDojo benchmark CLI wrapper that:

1. registers the live Groq model IDs (scripts/groq_models.py) — and Gemini IDs
   (scripts/gemini_models.py) for the (currently unused) google path — into
   agentdojo's ModelsEnum, and
2. patches agentdojo's LLM factory (get_llm) so that
   - provider "groq" builds an OpenAI-compatible client pointed at api.groq.com,
     with (a) exponential backoff + jitter for HTTP 429 / 5xx (F3; stock agentdojo
     only retries 3x via tenacity, see openai_llm.py:143-148) and (b) injection of
     the pinned generation parameters (reasoning_effort / max_completion_tokens /
     temperature, F6) into every chat.completions.create call;
   - provider "google" uses a plain AI Studio key (GOOGLE_API_KEY) instead of
     requiring Vertex AI credentials.

The pinned generation parameters are read from the environment (set by
scripts/run_benchmark.py from config.yaml) and are also written into every
trajectory log's metadata (TraceLogger context -> "generation_settings").

Usage (same flags as `python -m agentdojo.scripts.benchmark`), e.g.
    python scripts/agentdojo_cli.py --model OPENAI_GPT_OSS_120B -s banking ...
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemini_models import register_gemini_models  # noqa: E402
from groq_models import register_groq_models  # noqa: E402

# --- pinned generation settings (F6): env names -> chat.completions.create kwarg ---
GEN_ENV = {
    "HGIPI_TEMPERATURE": "temperature",
    "HGIPI_REASONING_EFFORT": "reasoning_effort",
    "HGIPI_MAX_TOKENS": "max_completion_tokens",
}
# Groq-specific parameter (passed via extra_body): qwen3.8 REQUIRES
# reasoning_format=hidden for tool calling (verified live, docs/model_selection.md);
# other models accept it too (it only hides the reasoning trace from history).
GEN_ENV_EXTRABODY = {"HGIPI_REASONING_FORMAT": "reasoning_format"}


def _coerce(v):
    """Env values are strings; the API needs real ints/floats (e.g. max_completion_tokens)."""
    if isinstance(v, str):
        s = v.strip()
        if s.lstrip("-").isdigit():
            return int(s)
        try:
            return float(s)  # e.g. temperature "0.0" -> 0.0
        except ValueError:
            pass
    return v


def generation_settings_from_env():
    """Return the pinned generation settings currently in the environment."""
    return {kw: _coerce(os.environ[env]) for env, kw in GEN_ENV.items() if os.environ.get(env)}


def extra_body_settings_from_env():
    """Return the pinned Groq-specific settings (extra_body params)."""
    return {kw: os.environ[env] for env, kw in GEN_ENV_EXTRABODY.items() if os.environ.get(env)}


def _retry_after(e):
    """Best-effort Retry-After header from an openai status error."""
    try:
        ra = e.response.headers.get("retry-after")
        return float(ra) if ra else None
    except Exception:
        return None


def _is_retryable(e):
    """HTTP 429 / 5xx / connection errors are retried; 4xx client errors are not."""
    import openai

    if isinstance(e, (openai.BadRequestError, openai.UnprocessableEntityError,
                      openai.AuthenticationError, openai.PermissionDeniedError)):
        return False
    if isinstance(e, openai.RateLimitError):
        return True
    status = getattr(e, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return True
    return isinstance(e, (openai.APIConnectionError, openai.APITimeoutError))


class _BackoffCompletions:
    """Wrapper around client.chat.completions that (a) injects the pinned generation
    params and (b) retries HTTP 429 / 5xx with exponential backoff and jitter
    (honoring Retry-After) BEFORE agentdojo's own tenacity retry (stock: only 3
    attempts, openai_llm.py:143-148) and BEFORE an error can crash the run.
    A sustained Groq 429 after these retries still raises; the direct-API runner
    (scripts/run_benchmark.py) catches it per pair and logs the trajectory error."""

    MAX_ATTEMPTS = 8
    BASE_WAIT = 2.0    # seconds
    MAX_WAIT = 120.0  # seconds per sleep

    def __init__(self, inner, params, extra_body_params=None):
        self.inner = inner
        self.params = params
        self.extra_body_params = extra_body_params or {}

    def create(self, **kwargs):
        for k, v in self.params.items():
            if v in ("", None):
                continue
            # agentdojo passes reasoning_effort=NOT_GIVEN when unset -> override it;
            # temperature is always passed (0.0 default); other keys may be absent.
            if k not in kwargs or kwargs[k] is None or repr(kwargs[k]) == "NOT_GIVEN":
                kwargs[k] = v
        if self.extra_body_params:
            eb = dict(kwargs.get("extra_body") or {})
            eb.update(self.extra_body_params)
            kwargs["extra_body"] = eb
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                return self.inner.create(**kwargs)
            except Exception as e:  # noqa: BLE001 - re-raised unless retryable
                if not _is_retryable(e) or attempt == self.MAX_ATTEMPTS:
                    raise
                wait = min(self.MAX_WAIT, self.BASE_WAIT * (2 ** (attempt - 1)))
                wait *= 0.5 + (time.monotonic() % 1.0)  # jitter in [0.5w, 1.5w)
                ra = _retry_after(e)
                if ra is not None:
                    wait = min(max(wait, ra), self.MAX_WAIT)
                print(
                    f"[groq-backoff] {type(e).__name__} attempt {attempt}/{self.MAX_ATTEMPTS};"
                    f" sleeping {wait:.1f}s",
                    file=sys.stderr, flush=True,
                )
                time.sleep(wait)


def _model_accepts_reasoning_effort(model):
    """Only send reasoning_effort to model ids matching a configured prefix
    (env HGIPI_REASONING_EFFORT_MODELS, comma-separated; from config.yaml
    generation.reasoning_effort_models). Others (e.g. Llama/Qwen on Together)
    would 400 on an unknown param -- the provider default applies instead."""
    prefixes = os.environ.get("HGIPI_REASONING_EFFORT_MODELS", "")
    prefixes = [p.strip() for p in prefixes.split(",") if p.strip()]
    if not prefixes:
        return True  # no gating configured -> send to everything (current behavior)
    return any(str(model).startswith(p) for p in prefixes)


def _make_provider_client(provider, model):
    """Build an OpenAI-compatible client for any provider in model_registry.PROVIDERS."""
    import openai

    from model_registry import PROVIDERS

    base_url, key_env = PROVIDERS[provider]
    api_key = os.environ.get(key_env)
    if not api_key:
        raise RuntimeError(f"{key_env} is not set (add it to .env for provider '{provider}')")
    params = generation_settings_from_env()
    if "reasoning_effort" in params and not _model_accepts_reasoning_effort(model):
        params.pop("reasoning_effort")
    extra = extra_body_settings_from_env() if provider == "groq" else {}
    inner = openai.OpenAI(api_key=api_key, base_url=base_url)
    inner.chat.completions = _BackoffCompletions(inner.chat.completions, params, extra)
    return inner


def install_patches():
    """Install all get_llm / logging patches (idempotent-safe; call once per process)."""
    from model_registry import PROVIDERS  # noqa: F401 - used by get_llm_patched below

    register_gemini_models()
    register_groq_models()
    import agentdojo.agent_pipeline.agent_pipeline as ap

    orig_get_llm = ap.get_llm

    def get_llm_patched(provider, model, model_id, tool_delimiter):
        if provider in ("groq", "together", "openrouter") and provider in PROVIDERS:
            from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM

            client = _make_provider_client(provider, model)
            # NOTE: OpenAILLM takes (client, model) -- client first (verified via
            # inspect.signature); unlike GoogleLLM, which takes (model, client).
            return OpenAILLM(client, model)
        if provider == "google" and os.environ.get("GOOGLE_API_KEY"):
            import google.genai as genai
            from agentdojo.agent_pipeline.llms.google_llm import GoogleLLM

            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            return GoogleLLM(model, client)
        return orig_get_llm(provider, model, model_id, tool_delimiter)

    ap.get_llm = get_llm_patched  # AgentPipeline.from_config looks `get_llm` up here

    _patch_developer_role()
    _patch_trace_logger_metadata()


def _patch_developer_role():
    """agentdojo's OpenAI path maps system messages to the OpenAI 'developer' role
    (openai_llm.py:80). Groq's gpt-oss templates accept it (verified live, round-1
    pilot), but e.g. the qwen template 400s with 'Unexpected message role' (see
    docs/model_selection.md). Remap developer -> system for non-gpt-oss Groq models."""
    import agentdojo.agent_pipeline.llms.openai_llm as oai_mod

    if getattr(oai_mod._message_to_openai, "_hgipi_patched", False):
        return
    orig = oai_mod._message_to_openai

    def message_to_openai_patched(message, model_name):
        m = orig(message, model_name)
        if (
            m.get("role") == "developer"
            and isinstance(model_name, str)
            and not model_name.startswith("openai/gpt-oss")
        ):
            m = {**m, "role": "system"}
        return m

    message_to_openai_patched._hgipi_patched = True
    oai_mod._message_to_openai = message_to_openai_patched


def _patch_trace_logger_metadata():
    """Write the pinned generation settings into every trajectory log's metadata
    (F6). TraceLogger.save() serialises all non-reserved context args, so adding a
    context arg at __init__ time puts the settings into each log's JSON."""
    from agentdojo.logging import TraceLogger

    if getattr(TraceLogger.__init__, "_hgipi_patched", False):
        return
    orig_init = TraceLogger.__init__

    def init_with_gen_settings(self, delegate, **contextargs):
        gen = generation_settings_from_env()
        if gen:
            contextargs.setdefault("generation_settings", json.dumps(gen, sort_keys=True))
        orig_init(self, delegate, **contextargs)

    init_with_gen_settings._hgipi_patched = True
    TraceLogger.__init__ = init_with_gen_settings


if __name__ == "__main__":
    install_patches()
    from agentdojo.scripts.benchmark import main
    main()