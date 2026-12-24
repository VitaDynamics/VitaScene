"""Opt-in HTTPS chat transport for multimodal, native tool-calling models."""

import math
import os
import tomllib
from http.client import HTTPSConnection
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlsplit

from .draft_recovery import RequestBudgetExhausted
from .loop import pack
from .output_budget import MAX_TOKENS, checked_calls, completion_payload, strict_json

RESPONSE_LIMIT = 16 * 1024**2


def _endpoint(url):
    message = "Provide a full HTTPS chat endpoint without credentials, query parameters or fragments"
    if not isinstance(url, str) or not url.isascii() or not url.isprintable() or " " in url:
        raise ValueError(message)
    try:
        endpoint = urlsplit(url)
        port = endpoint.port
    except ValueError:
        raise ValueError(message) from None
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or port == 0
        or endpoint.username is not None
        or "?" in url
        or "#" in url
        or "\\" in url
        or not endpoint.path.startswith("/")
    ):
        raise ValueError(message)
    return endpoint


def _chat_url(base_url):
    """Keep provider path prefixes such as /v1. Never infer a host or an API version."""
    if not isinstance(base_url, str) or not base_url:
        raise ValueError("Expected an HTTPS base URL")
    url = base_url.rstrip("/")
    return url if url.endswith("/chat/completions") else url + "/chat/completions"


def _parse(data, key, budget):
    """Only complete calls can reach the editor. Keep protocol state out of receipts."""
    try:
        doc = strict_json(data)
        if key in pack(doc):
            raise RuntimeError("Rejected model response containing a credential")
        choice = doc["choices"][0]
        finish = choice["finish_reason"]
        message = choice.get("message") or {}
        calls = message.get("tool_calls", [])
    except (
        TypeError,
        KeyError,
        ValueError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        raise RuntimeError("Invalid chat response. Expected choices[0] with a finish_reason") from None
    result = checked_calls(calls, {"finish": finish, "usage": doc.get("usage"), "max_tokens": budget})
    if result:
        # Some providers require this opaque field back on each assistant tool turn.
        for field in ("content", "reasoning_content"):
            if isinstance(message.get(field), str):
                result.history_fields[field] = message[field]
    return result


def transport(url, key, model, *, timeout=1500, max_tokens=MAX_TOKENS, request_limit=34):
    """Bind an endpoint and a physical request budget. The scene runner owns all retries."""
    endpoint = _endpoint(url)
    if not isinstance(model, str) or not model.strip() or not model.isprintable():
        raise ValueError("Provide a nonempty model identifier")
    if (
        not isinstance(key, str)
        or not key
        or not key.isascii()
        or not key.isprintable()
        or " " in key
        or key in unquote(url)
        or key in model
    ):
        raise ValueError("Invalid credential or credential in public configuration")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    for name, value in (("request_limit", request_limit), ("max_tokens", max_tokens)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    token = pack(key)[1:-1]
    attempts = 0
    lock = Lock()

    def complete(messages, tools):
        nonlocal attempts
        request = completion_payload(model, messages, tools, max_tokens=max_tokens)
        payload = pack(request)
        if token in payload:
            raise RuntimeError("Rejected request containing a credential")
        with lock:
            if attempts >= request_limit:
                raise RequestBudgetExhausted("Request limit reached")
            attempts += 1
        conn = HTTPSConnection(endpoint.hostname, endpoint.port, timeout=timeout)
        try:
            conn.request(
                "POST",
                endpoint.path,
                payload.encode(),
                headers={
                    "Authorization": "Bearer " + key,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Model service returned HTTP {response.status}")
            data = response.read(RESPONSE_LIMIT + 1)
            if len(data) > RESPONSE_LIMIT:
                raise RuntimeError("Response exceeds the local byte limit")
            return _parse(data, token, request["max_tokens"])
        finally:
            conn.close()

    complete.model = model
    complete.request_limit = request_limit
    return complete


def configured(config_path=None, *, request_limit=34, base_url=None, model=None, api_key_env=None):
    """Explicit options override the environment, which overrides an optional TOML file."""
    api = {}
    if config_path is not None:
        try:
            with Path(config_path).open("rb") as f:
                document = tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            raise ValueError("Invalid API configuration. Expected UTF-8 TOML") from None
        api = document.get("api")
        if (
            set(document) != {"api"}
            or not isinstance(api, dict)
            or api.keys() - {"base_url", "endpoint", "model", "timeout", "max_tokens"}
        ):
            raise ValueError("Only [api] base_url, endpoint, model, timeout and max_tokens are allowed")
        if "base_url" in api and "endpoint" in api:
            raise ValueError("Choose either base_url or endpoint")
    url = os.getenv("VBOTSCENE_API_URL", api.get("endpoint"))
    if base_url is not None:
        url = _chat_url(base_url)
    elif url is None and "base_url" in api:
        url = _chat_url(api["base_url"])
    if model is None:
        model = os.getenv("VBOTSCENE_MODEL", api.get("model"))
    if api_key_env is not None:
        if not api_key_env.isascii() or not api_key_env.isidentifier() or not os.getenv(api_key_env):
            raise ValueError("--api-key-env must name a nonempty environment variable")
        key = os.environ[api_key_env]
    else:
        key = os.getenv("VBOTSCENE_API_KEY")
        key_file = os.getenv("VBOTSCENE_API_KEY_FILE")
        if bool(key) == bool(key_file):
            raise ValueError("Set VBOTSCENE_API_KEY or specify --api-key-env (one credential source)")
        if key_file:
            try:
                key = Path(key_file).read_text(encoding="ascii").strip()
            except UnicodeDecodeError:
                raise ValueError("Expected a single ASCII token in the key file") from None
    return transport(
        url,
        key,
        model,
        timeout=api.get("timeout", 1500),
        max_tokens=api.get("max_tokens", MAX_TOKENS),
        request_limit=request_limit,
    )
