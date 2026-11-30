"""Local-only client for an OpenAI-compatible vLLM server.

Safety properties
- the base URL must resolve to a loopback address (127.0.0.1, ::1 or localhost); anything else raises;
- proxies from the environment are ignored (requests.Session.trust_env = False), so clinical text cannot
  be routed through an HTTP(S)_PROXY;
- the served model id is checked against the expected id before use;
- errors never include prompt or response text, only counts and error classes.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import jsonschema
import requests

LOOPBACK_NAMES = {"localhost"}


class EndpointNotLocal(RuntimeError):
    pass


class LLMError(RuntimeError):
    """Carries an error class and attempt count only (no text)."""


def assert_local(base_url: str) -> None:
    u = urlparse(base_url)
    if u.scheme != "http":
        raise EndpointNotLocal(f"scheme {u.scheme!r} not allowed (local http only)")
    host = u.hostname or ""
    if host in LOOPBACK_NAMES:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    else:
        addrs = {host}
    for a in addrs:
        try:
            if not ipaddress.ip_address(a).is_loopback:
                raise EndpointNotLocal(f"host {host!r} is not loopback")
        except ValueError as e:
            raise EndpointNotLocal(f"host {host!r} is not an IP literal or localhost") from e


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: list = field(default_factory=list)

    def add(self, other: "Usage"):
        self.calls += other.calls
        self.failures += other.failures
        self.retries += other.retries
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency_s.extend(other.latency_s)


class LocalLLM:
    def __init__(self, base_url: str, model: str, timeout: int = 300, seed: int = 0,
                 structured_mode: str = "json_schema", max_retries: int = 2):
        assert_local(base_url)
        self.base = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.seed = seed
        self.structured_mode = structured_mode   # json_schema | guided_json | none
        self.max_retries = max_retries
        self.s = requests.Session()
        self.s.trust_env = False

    def served_models(self) -> list[str]:
        r = self.s.get(self.base + "/models", timeout=30)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def check(self) -> None:
        ids = self.served_models()
        if self.model not in ids:
            raise LLMError(f"expected served model id not found (served: {len(ids)} ids)")

    def _payload(self, messages, schema, max_tokens, temperature, name):
        p = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
             "top_p": 1.0, "seed": self.seed}
        if schema is not None:
            if self.structured_mode == "json_schema":
                p["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": name, "schema": schema, "strict": True}}
            elif self.structured_mode == "guided_json":
                p["structured_outputs"] = {"json": schema}
        return p

    def chat_json(self, messages, schema: dict | None, max_tokens: int = 1024, temperature: float = 0.0,
                  name: str = "output", usage: Usage | None = None) -> dict:
        """One structured call with bounded retries. Validates against schema; never logs text."""
        usage = usage if usage is not None else Usage()
        last = "unknown"
        for attempt in range(self.max_retries + 1):
            t0, finish = time.time(), None
            try:
                r = self.s.post(self.base + "/chat/completions",
                                json=self._payload(messages, schema, max_tokens, temperature, name),
                                timeout=self.timeout)
                dt = time.time() - t0
                usage.calls += 1
                usage.latency_s.append(round(dt, 4))
                if r.status_code != 200:
                    last = f"http_{r.status_code}"
                    raise LLMError(last)
                js = r.json()
                u = js.get("usage") or {}
                usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
                usage.completion_tokens += int(u.get("completion_tokens") or 0)
                content = js["choices"][0]["message"].get("content") or ""
                finish = js["choices"][0].get("finish_reason")
                obj = json.loads(_strip_fences(content))
                if schema is not None:
                    jsonschema.validate(obj, schema)
                return obj
            except json.JSONDecodeError:
                last = "truncated" if finish == "length" else "malformed_json"
            except jsonschema.ValidationError:
                last = "schema_invalid"
            except requests.RequestException as e:
                last = f"transport_{type(e).__name__}"
            except LLMError:
                pass
            except (KeyError, IndexError, TypeError):
                last = "bad_response_shape"
            if attempt < self.max_retries:
                usage.retries += 1
        usage.failures += 1
        raise LLMError(last)


def chat_text(llm: "LocalLLM", messages, max_tokens: int = 3000, usage: "Usage | None" = None) -> tuple[str, str]:
    """Unconstrained text completion (used only for note regeneration). Returns (text, finish_reason)."""
    usage = usage if usage is not None else Usage()
    p = {"model": llm.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
         "seed": llm.seed}
    t0 = time.time()
    r = llm.s.post(llm.base + "/chat/completions", json=p, timeout=llm.timeout)
    usage.calls += 1
    usage.latency_s.append(round(time.time() - t0, 4))
    if r.status_code != 200:
        usage.failures += 1
        raise LLMError(f"http_{r.status_code}")
    js = r.json()
    u = js.get("usage") or {}
    usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
    usage.completion_tokens += int(u.get("completion_tokens") or 0)
    return js["choices"][0]["message"].get("content") or "", js["choices"][0].get("finish_reason") or ""


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    i, j = s.find("{"), s.rfind("}")
    return s[i:j + 1] if i >= 0 and j > i else s
