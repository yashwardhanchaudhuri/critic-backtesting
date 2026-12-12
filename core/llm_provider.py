"""Send the evaluator's prompts to the configured judge provider."""

from __future__ import annotations

import logging
import time

from .config import AppConfig, LLMModelConfig

logger = logging.getLogger(__name__)


class LLMProvider:
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
    ):
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        clients = {
            "openai": self._call_openai,
            "anthropic": self._call_anthropic,
            "gemini": self._call_gemini,
        }
        if self.provider not in clients:
            raise ValueError(f"Unknown judge provider: {self.provider!r}")
        self._call = clients[self.provider]

    @classmethod
    def from_config(cls, app_config: AppConfig, llm_config: LLMModelConfig) -> LLMProvider:
        return cls(
            provider=llm_config.provider,
            model=llm_config.model,
            api_key=app_config.get_api_key(llm_config.provider),
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
        )

    def complete(self, system: str, user: str, *, call_label: str = "") -> str:
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._call(system, user)
            except Exception as error:
                last_error = str(error)
                if self.api_key:
                    last_error = last_error.replace(self.api_key, "[REDACTED]")
                logger.warning(
                    "%s/%s %s attempt %d: %s",
                    self.provider, self.model, call_label or "completion", attempt, last_error,
                )
                if attempt < self.max_retries:
                    delay = self.retry_backoff * attempt
                    message = last_error.lower()
                    if self.provider == "anthropic" and any(
                        term in message for term in ("rate limit", "rate_limit", "429", "tokens per minute")
                    ):
                        delay = max(delay, 60.0)
                    time.sleep(delay)
        raise RuntimeError(f"{self.provider}/{self.model} judge call failed: {last_error}")

    def _call_openai(self, system: str, user: str) -> str:
        import openai

        client = openai.OpenAI(api_key=self.api_key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        kwargs = {"model": self.model, "messages": messages}
        # GPT-6 Luna uses the API's default temperature.
        if self.model != "gpt-6-luna":
            kwargs["temperature"] = self.temperature
        try:
            reply = client.chat.completions.create(**kwargs, max_completion_tokens=self.max_tokens)
        except openai.BadRequestError as error:
            if "max_completion_tokens" not in str(error):
                raise
            reply = client.chat.completions.create(**kwargs, max_tokens=self.max_tokens)
        return reply.choices[0].message.content.strip()

    def _call_anthropic(self, system: str, user: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.api_key)
        with client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": user}],
        ) as stream:
            return "".join(stream.text_stream).strip()

    def _call_gemini(self, system: str, user: str) -> str:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(model_name=self.model, system_instruction=system or None)
        reply = model.generate_content(
            user,
            generation_config=genai.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
            ),
        )
        return reply.text.strip()
