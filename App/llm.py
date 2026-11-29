"""LLM client for TrailGuard-PK. Any OpenAI-compatible chat endpoint works:

  Groq (free key)      LLM_BASE_URL=https://api.groq.com/openai/v1                          LLM_MODEL=llama-3.3-70b-versatile
  Google Gemini        LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/  LLM_MODEL=gemini-2.5-flash
  OpenAI               LLM_BASE_URL=https://api.openai.com/v1                               LLM_MODEL=gpt-4o-mini
  Ollama (local)       LLM_BASE_URL=http://localhost:11434/v1                               LLM_MODEL=llama3.1:8b

Settings are read from the environment or from a .env file in the project root (copy config.example.env).
Both evaluation modes use the same configured model ID, temperature and token limit.
A routing model ID such as openrouter/free can select a different model for each call.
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
    """Return (text, info), with backoff on rate limits and one retry for an empty reply."""
    cfg = settings()
    if not cfg["api_key"] and "localhost" not in cfg["base_url"]:
        raise LLMError("No LLM_API_KEY set. Copy config.example.env to .env and add your key.")
    from openai import OpenAI, RateLimitError, APIError
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"] or "ollama")
    wait = 10
    retried_empty_reply = False
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(
                model=cfg["model"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            model = getattr(resp, "model", None) or cfg["model"]
            choice = resp.choices[0] if resp.choices else None
            text = (choice.message.content or "").strip() if choice else ""
            if not text:
                if not retried_empty_reply and attempt < retries:
                    retried_empty_reply = True
                    time.sleep(2)
                    continue
                reason = getattr(choice, "finish_reason", None) or "unknown"
                raise LLMError(f"No answer text from {model} (finish_reason={reason}).")

            usage = getattr(resp, "usage", None)
            info = dict(model=model, seconds=round(time.time() - t0, 2),
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None))
            return text, info
        except RateLimitError:
            if attempt == retries:
                raise LLMError("Rate limit reached; wait a minute and try again.")
            time.sleep(wait); wait *= 2
        except APIError as e:
            raise LLMError(f"LLM API error: {e}")
