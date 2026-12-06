"""
llm.py - talks to the CAIMEx API (OpenAI-style chat completions) over plain HTTPS. No SDK.

    Endpoint : https://api.caimex.ai/v1/chat/completions
    Key      : CAIMEX_API_KEY in .env (or Hugging Face Secrets)
    Model    : caimex/auto (CAIMEX_MODEL changes it)
"""

import json
import os
import ssl
import urllib.error
import urllib.request

BASE_URL = os.getenv("CAIMEX_BASE_URL", "https://api.caimex.ai/v1").rstrip("/")
KEY_NAME = "CAIMEX_API_KEY"


class LLMError(Exception):
    """A failed call. `status` is the HTTP status (0 = could not connect)."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def read_key() -> str:
    """The key from the environment, ignoring stray spaces or quotes from copy-paste."""
    key = os.getenv(KEY_NAME, "").strip().strip("'\"").strip()
    return "" if key == "your_key_here" else key


def model() -> str:
    return os.getenv("CAIMEX_MODEL", "caimex/auto").strip() or "caimex/auto"


def generate(api_key: str, model_name: str, prompt: str, system: str = "", temperature: float = 0.3,
             max_tokens: int = 4096, timeout: int = 40) -> str:
    """Send one prompt, return the reply text. Raises LLMError on any failure."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model_name, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    request = urllib.request.Request(
        BASE_URL + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                 "User-Agent": "hallucination-hunt/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context()) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", "replace")
        try:
            error = json.loads(raw)["error"]
            raw = error["message"] if isinstance(error, dict) else error
        except (ValueError, KeyError, TypeError):
            pass
        raise LLMError(err.code, str(raw)[:400]) from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise LLMError(0, f"Could not connect: {err}") from err
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as err:
        raise LLMError(200, f"CAIMEx returned no text: {str(data)[:200]}") from err
    if not text.strip():
        raise LLMError(200, "CAIMEx returned an empty reply.")
    return text


def explain(err: LLMError) -> str:
    """A friendly one-line reason for a failure."""
    if err.status == 0:
        return "Could not reach CAIMEx. Check your internet connection, a VPN or a firewall."
    if err.status in (401, 403):
        return "CAIMEx rejected the API key. Check CAIMEX_API_KEY in your .env file."
    if err.status == 402:
        return "The CAIMEx account is out of credit."
    if err.status == 429:
        return "CAIMEx rate limit reached. Wait a minute and try again."
    return "The tutor could not be reached just now. Wait a few seconds and try again."
