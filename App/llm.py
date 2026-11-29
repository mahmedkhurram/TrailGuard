"""LLM client for TrailGuard-PK. Any OpenAI-compatible chat endpoint works:

  Groq (free key)      LLM_BASE_URL=https://api.groq.com/openai/v1                          LLM_MODEL=llama-3.3-70b-versatile
  Google Gemini        LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/  LLM_MODEL=gemini-2.5-flash
  OpenAI               LLM_BASE_URL=https://api.openai.com/v1                               LLM_MODEL=gpt-4o-mini
  OpenRouter           LLM_BASE_URL=https://openrouter.ai/api/v1                            LLM_MODEL=meta-llama/llama-3.3-70b-instruct
                       (use ONE fixed model id, not the "openrouter/free" router: the router picks a different
                        free model per request, so the two evaluation conditions would not use the same LLM)
  Ollama (local)       LLM_BASE_URL=http://localhost:11434/v1                               LLM_MODEL=llama3.1:8b

Settings are read from the environment or from a .env file in the project root (copy config.example.env).
The same model, temperature and token limit are used for the LLM-only and the KG-grounded condition.
"""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def settings():
    return dict(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
                api_key=os.getenv("LLM_API_KEY", ""),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
                max_tokens=int(os.getenv("LLM_MAX_TOKENS", "700")))


class LLMError(RuntimeError):
    pass


def chat(system, user, retries=4):
    """Send one chat request; returns (text, info). Retries on rate limits (HTTP 429) with back-off."""
    cfg = settings()
    if not cfg["api_key"] and "localhost" not in cfg["base_url"]:
        raise LLMError("No LLM_API_KEY set. Copy config.example.env to .env and add your key.")
    from openai import OpenAI, RateLimitError, APIError
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"] or "ollama")
    wait = 10
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(
                model=cfg["model"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            usage = getattr(resp, "usage", None)
            info = dict(model=cfg["model"], seconds=round(time.time() - t0, 2),
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None))
            return resp.choices[0].message.content.strip(), info
        except RateLimitError as e:
            detail = _detail(e)
            # A per-day quota will not come back by waiting, and on OpenRouter failed calls also count
            # towards the daily limit, so stop at once instead of retrying.
            if "per-day" in detail or "per day" in detail or "daily" in detail.lower() or attempt == retries:
                raise LLMError(f"Rate limit (HTTP 429) from {cfg['base_url']}: {detail}")
            time.sleep(wait); wait *= 2
        except APIError as e:
            raise LLMError(f"LLM API error: {_detail(e)}")


def _detail(e):
    """The provider's own error text (e.g. 'Rate limit exceeded: free-models-per-day')."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        msg = err.get("message") if isinstance(err, dict) else str(err)
        meta = err.get("metadata") if isinstance(err, dict) else None
        raw = meta.get("raw") if isinstance(meta, dict) else None
        return " | ".join(str(s) for s in (msg, raw) if s) or str(e)
    return str(e)
