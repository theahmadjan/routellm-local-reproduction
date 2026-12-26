"""Client for the two local llama.cpp chat servers ("weak" and "strong")."""
import json

import httpx

from .config import URLS


def chat(which, messages, max_tokens=512, temperature=0.0, client=None):
    r = (client or httpx).post(f"{URLS[which]}/v1/chat/completions", timeout=300, json={
        "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": 0})
    r.raise_for_status()
    j = r.json()
    return {"text": j["choices"][0]["message"]["content"], "finish": j["choices"][0]["finish_reason"],
            "in_tokens": j["usage"]["prompt_tokens"], "out_tokens": j["usage"]["completion_tokens"]}


def stream(which, messages, max_tokens=1024):
    """Yields text chunks, then one final dict of token counts."""
    usage = {}
    with httpx.stream("POST", f"{URLS[which]}/v1/chat/completions", timeout=300, json={
            "messages": messages, "max_tokens": max_tokens, "temperature": 0.7, "stream": True,
            "stream_options": {"include_usage": True}}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("error"):
                raise RuntimeError(j["error"])
            if j.get("usage"):
                usage = {"in_tokens": j["usage"]["prompt_tokens"], "out_tokens": j["usage"]["completion_tokens"]}
            for c in j.get("choices", []):
                if c["delta"].get("content"):
                    yield c["delta"]["content"]
    yield usage
