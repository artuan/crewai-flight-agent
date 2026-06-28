"""Provider-agnostic LLM factory.

CrewAI runs on LiteLLM, which talks to every provider through ONE interface:
a "provider/model" string. So "supporting multiple providers" doesn't mean
multiple SDKs or code paths — it means a single switch (LLM_PROVIDER) that
picks which preset to build. Keep every key you have in .env; flip the switch
to choose which one runs.
"""

import os

from crewai import LLM

# Each preset = the LiteLLM model string + which env var holds its key.
# `base_url` is only needed for local/self-hosted servers (e.g. Ollama).
_PRESETS = {
    "openai": dict(model="openai/gpt-4o-mini",           key_env="OPENAI_API_KEY"),
    "gemini": dict(model="gemini/gemini-2.0-flash",      key_env="GEMINI_API_KEY"),
    "groq":   dict(model="groq/llama-3.3-70b-versatile", key_env="GROQ_API_KEY"),
    "ollama": dict(model="ollama/llama3.1",              key_env=None,
                   base_url="http://localhost:11434"),
}


def get_llm() -> LLM:
    """Build the LLM chosen by LLM_PROVIDER (defaults to openai)."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider not in _PRESETS:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}. "
            f"Choose one of: {', '.join(_PRESETS)}."
        )
    preset = _PRESETS[provider]

    # LLM_MODEL lets you override the default model without touching this file.
    kwargs = {"model": os.getenv("LLM_MODEL", preset["model"]), "temperature": 0.2}

    if preset["key_env"]:
        key = os.getenv(preset["key_env"])
        if not key:
            raise ValueError(
                f"LLM_PROVIDER={provider} needs {preset['key_env']} set in your .env."
            )
        kwargs["api_key"] = key

    if preset.get("base_url"):
        kwargs["base_url"] = preset["base_url"]

    return LLM(**kwargs)
