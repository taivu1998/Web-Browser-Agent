import unittest
from unittest.mock import MagicMock, patch

from src.model import VLMClient


class VLMClientTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {
                "name": "claude-3-5-sonnet-20241022",
                "system_prompt": "system",
                "max_tokens": 256,
                "temperature": 0.7,
            }
        }

    @patch("src.model.anthropic.Anthropic")
    def test_temperature_is_forwarded_to_api(self, anthropic_cls):
        fake_response = MagicMock()
        fake_response.usage.input_tokens = 1
        fake_response.usage.output_tokens = 1
        fake_response.content = [MagicMock(text='{"thought": "ok", "action": "wait"}')]

        fake_client = MagicMock()
        fake_client.messages.create.return_value = fake_response
        anthropic_cls.return_value = fake_client

        client = VLMClient(self.config)
        client.predict([], "aGVsbG8=", "test instruction")

        kwargs = fake_client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.7)

    @patch("src.model.anthropic.Anthropic")
    def test_invalid_decision_payload_is_normalized(self, anthropic_cls):
        anthropic_cls.return_value = MagicMock()
        client = VLMClient(self.config)
        normalized = client._normalize_decision(
            {
                "thought": 123,
                "action": "custom_action",
                "element_id": "7",
                "text": None,
            }
        )

        self.assertEqual(normalized["thought"], "123 Invalid action 'custom_action' returned by model.")
        self.assertEqual(normalized["action"], "custom_action")
        self.assertEqual(normalized["element_id"], 7)
        self.assertEqual(normalized["text"], "")


if __name__ == "__main__":
    unittest.main()
