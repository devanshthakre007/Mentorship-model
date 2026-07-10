from __future__ import annotations

import logging
from typing import Optional

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful, clear assistant. "
    "Answer directly and proportionally to the question — short for greetings, fuller when needed."
)


class PlainLLMChat:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.settings.openai_api_key:
                return None
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
            )
        return self._client

    def chat(self, message: str, history: Optional[list[dict[str, str]]] = None) -> str:
        client = self._get_client()
        if client is None:
            return "LLM chat is unavailable — set OPENAI_API_KEY in your environment."

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": message})

        try:
            resp = client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0.7,
                max_tokens=900,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Plain LLM chat failed: %s", exc)
            return "Something went wrong talking to the LLM. Try again in a moment."
