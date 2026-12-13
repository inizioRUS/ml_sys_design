"""OpenRouter, one HTTP call per completion, no implicit retries."""

import json
import os
import time

import requests
from common import CHAT_MODEL


class LLM:
    def __init__(self, model=CHAT_MODEL):
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY in environment")
        self.model = model
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {key}"})
        self.calls = []

    def complete(self, system, prompt, max_tokens=1200, structured=False):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        if structured:
            payload["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        record = {
            "model": self.model,
            "cost_usd": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "status": "error",
        }
        self.calls.append(record)
        try:
            response = self.session.post(
                "https://openrouter.ai/api/v1/chat/completions", json=payload, timeout=60
            )
            response.raise_for_status()
            data = response.json()
            u = data.get("usage") or {}
            record.update(
                cost_usd=u.get("cost"),
                prompt_tokens=u.get("prompt_tokens"),
                completion_tokens=u.get("completion_tokens"),
                model=data.get("model", self.model),
                generation_id=data.get("id"),
            )
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or choice.get("finish_reason") in ("length", "content_filter")
            ):
                raise ValueError("Empty or incomplete LLM output")
            value = json.loads(text) if structured else text.strip()
            if structured and not isinstance(value, dict):
                raise ValueError("Expected JSON object")
            record["status"] = "ok"
            return value
        finally:
            record["latency_s"] = time.perf_counter() - start


def usage(calls):
    def total(key):
        values = [c.get(key) for c in calls]
        return sum(values) if all(isinstance(v, (int, float)) for v in values) else None

    return {
        "llm_calls": len(calls),
        "cost_usd": total("cost_usd"),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
    }
