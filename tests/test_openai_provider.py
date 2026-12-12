import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core.llm_provider import LLMProvider


class OpenAIProviderTests(unittest.TestCase):
    def test_luna_uses_default_temperature(self):
        for model, expected_options in (
            ("gpt-6-luna", {}),
            ("gpt-5.2-2025-12-11", {"temperature": 0.0}),
        ):
            with self.subTest(model=model):
                response = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="PONG"))],
                    usage=None,
                )
                create = Mock(return_value=response)
                api = SimpleNamespace(
                    OpenAI=lambda **_: SimpleNamespace(
                        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                    ),
                )
                provider = LLMProvider("openai", model, max_tokens=32, max_retries=1)
                with patch.dict(sys.modules, {"openai": api}):
                    self.assertEqual(provider.complete("Reply with PONG.", "PING"), "PONG")
                create.assert_called_once_with(
                    model=model,
                    messages=[
                        {"role": "system", "content": "Reply with PONG."},
                        {"role": "user", "content": "PING"},
                    ],
                    max_completion_tokens=32,
                    **expected_options,
                )
