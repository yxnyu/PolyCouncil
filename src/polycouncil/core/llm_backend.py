"""Unified LLM backend — drop-in replacement for `copilot -p`.

Routes to OpenAI / Anthropic / Google SDKs based on model name.
Set API keys via environment variables:
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY (or GEMINI_API_KEY)

Optional: set OPENAI_BASE_URL for compatible proxies (e.g. Azure, vLLM, ollama).

Usage:
    from llm_backend import call_llm
    text = call_llm("Explain polymers", model="gpt-5.2")
"""
from __future__ import annotations

import os
import time

# ---------------------------------------------------------------------------
# Model routing
# ---------------------------------------------------------------------------

def _provider(model: str) -> str:
    m = model.lower()
    if any(k in m for k in ("gpt", "o1", "o3", "o4")):
        return "openai"
    if any(k in m for k in ("claude",)):
        return "anthropic"
    if any(k in m for k in ("gemini", "gemma")):
        return "google"
    # Fallback: treat as OpenAI-compatible (works with proxies / ollama)
    return "openai"


# ---------------------------------------------------------------------------
# Per-provider call implementations
# ---------------------------------------------------------------------------

def _call_openai(prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    try:
        from openai import OpenAI
    except ImportError as err:
        raise ImportError("pip install openai  — openai SDK is required") from err

    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        **({"base_url": base_url} if base_url else {}),
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def _call_anthropic(prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    try:
        import anthropic
    except ImportError as err:
        raise ImportError("pip install anthropic  — anthropic SDK is required") from err

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    # Anthropic returns content blocks
    parts = []
    for block in resp.content:
        if hasattr(block, "text"):
            parts.append(block.text)
    return "".join(parts)


def _call_google(prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    try:
        import google.generativeai as genai
    except ImportError as err:
        raise ImportError("pip install google-generativeai  — google SDK is required") from err

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)

    gen_model = genai.GenerativeModel(model)
    gen_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    resp = gen_model.generate_content(prompt, generation_config=gen_config)
    return resp.text or ""


_PROVIDERS = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "google": _call_google,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    model: str = "gpt-4o",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    retries: int = 2,
    retry_delay: float = 3.0,
) -> str:
    """Send *prompt* to *model* and return the response text.

    Automatically routes to the correct provider SDK based on model name.
    Retries on transient errors (rate-limit, network, missing finish_reason).
    """
    if not model:
        model = "gpt-4o"

    provider = _provider(model)
    fn = _PROVIDERS[provider]

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            text = fn(prompt, model, temperature, max_tokens)
            return text.strip()
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            # Retry on transient errors
            transient = any(k in err_str for k in (
                "rate_limit", "rate limit", "429", "500", "502", "503",
                "overloaded", "timeout", "missing finish_reason",
                "invalid_request_body",
            ))
            if transient and attempt < retries - 1:
                time.sleep(retry_delay * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Backwards-compatible wrapper (matches run_copilot signature)
# ---------------------------------------------------------------------------

def run_copilot(prompt: str, model: str = "", extra_args: list[str] | None = None) -> str:
    """Drop-in replacement for the old subprocess-based run_copilot.

    The *extra_args* parameter is accepted for compatibility but ignored
    (the old copilot CLI flags like --allow-all-tools are not needed for
    direct API calls).
    """
    return call_llm(prompt, model=model)


def run_copilot_polish(prompt: str, model: str = "", allow_all: bool = False) -> str:
    """Drop-in replacement for polish_council_report.py's run_copilot."""
    return call_llm(prompt, model=model)
