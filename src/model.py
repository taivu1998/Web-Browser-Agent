import json
import os
import time
from typing import Any, Dict, List, Tuple

import anthropic

# Claude pricing per 1M tokens (as of 2024)
PRICING = {
    "claude-3-5-sonnet-20240620": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    "claude-3-sonnet-20240229": {"input": 3.00, "output": 15.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
}

ALLOWED_ACTIONS = {
    "click",
    "type",
    "press_enter",
    "scroll_down",
    "scroll_up",
    "wait",
    "back",
    "navigate",
    "done",
}

MAX_RETRIES = 3
RETRY_DELAY_BASE = 2.0
EXPONENTIAL_BACKOFF = True


class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(self, requests_per_second: float = 5.0):
        self.min_interval = 1.0 / requests_per_second
        self.last_request_time = 0.0

    def wait_if_needed(self) -> None:
        """Wait if necessary to maintain rate limit."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()


class VLMClient:
    """
    Wrapper for Claude 3.5 Sonnet.
    Handles message formatting, robust JSON parsing, cost tracking, retry logic, and rate limiting.
    """

    def __init__(self, config: Dict[str, Any]):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model_name = config["model"]["name"]
        self.system_prompt = config["model"]["system_prompt"]
        self.max_tokens = config["model"]["max_tokens"]
        self.temperature = config["model"].get("temperature", 0.0)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.rate_limiter = RateLimiter(requests_per_second=5.0)

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on token usage."""
        pricing = PRICING.get(self.model_name, {"input": 3.00, "output": 15.00})
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost

    def _make_api_request(self, messages: List[Dict[str, Any]]) -> anthropic.types.Message:
        """Make API request with retry logic."""
        self.rate_limiter.wait_if_needed()

        last_exception = None

        for attempt in range(MAX_RETRIES):
            try:
                return self.client.messages.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=self.system_prompt,
                    messages=messages,
                )
            except anthropic.RateLimitError as exc:
                last_exception = exc
                if attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2 ** attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue
            except anthropic.APIConnectionError as exc:
                last_exception = exc
                if attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2 ** attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue
            except anthropic.APIStatusError as exc:
                last_exception = exc
                if exc.status_code >= 500 and attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2 ** attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue

        raise last_exception

    def _extract_json_string(self, raw_text: str) -> str:
        """Extract the most likely JSON payload from a model response."""
        json_str = raw_text.strip()
        if "```json" in json_str:
            return json_str.split("```json", 1)[1].split("```", 1)[0].strip()
        if "```" in json_str:
            return json_str.split("```", 1)[1].split("```", 1)[0].strip()
        if "{" in json_str and "}" in json_str:
            start = json_str.find("{")
            end = json_str.rfind("}") + 1
            return json_str[start:end]
        return json_str

    def _normalize_decision(self, parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize parsed decision payloads into the schema expected by the agent."""
        action = parsed.get("action", "wait")
        if not isinstance(action, str):
            action = "wait"
        action = action.strip()

        thought = parsed.get("thought", "")
        if not isinstance(thought, str):
            thought = str(thought)

        raw_element_id = parsed.get("element_id")
        element_id = None
        if raw_element_id not in (None, ""):
            try:
                element_id = int(raw_element_id)
            except (TypeError, ValueError):
                element_id = None

        text = parsed.get("text", "")
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)

        if action not in ALLOWED_ACTIONS:
            thought = (
                f"{thought} Invalid action '{action}' returned by model."
            ).strip()

        return {
            "thought": thought,
            "action": action,
            "element_id": element_id,
            "text": text,
        }

    def predict(
        self, history: List[Dict[str, Any]], b64_img: str, instruction: str
    ) -> Tuple[Dict[str, Any], float]:
        """
        Sends request to VLM.
        History is managed by the Agent loop (Sliding Window).

        Returns:
            Tuple of (decision dict, cost in USD)
        """
        action_prompt = """Objective: {instruction}

Analyze the screenshot and decide the next action. Available actions:
- click: Click on an element. Requires element_id.
- type: Type text (after clicking an input field). Requires text.
- press_enter: Press the Enter key.
- scroll_down: Scroll the page down.
- scroll_up: Scroll the page up.
- wait: Wait for the page to load.
- back: Go back to the previous page.
- navigate: Navigate to a URL. Requires text (the URL).
- done: Task is complete.

Return ONLY valid JSON in this exact format:
{{"thought": "your reasoning about what to do next", "action": "action_name", "element_id": number_or_null, "text": "text_if_needed_or_null"}}""".format(
            instruction=instruction
        )

        messages = history + [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64_img,
                        },
                    },
                    {"type": "text", "text": action_prompt},
                ],
            }
        ]

        raw_text = ""
        try:
            response = self._make_api_request(messages)

            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            cost = self._calculate_cost(input_tokens, output_tokens)

            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost += cost

            raw_text = response.content[0].text
            parsed = json.loads(self._extract_json_string(raw_text))
            return self._normalize_decision(parsed), cost
        except json.JSONDecodeError as exc:
            return {
                "action": "wait",
                "thought": (
                    f"JSON Parse Error: {exc}. Raw response: "
                    f"{raw_text[:200] if raw_text else 'N/A'}"
                ),
                "element_id": None,
                "text": "",
            }, 0.0
        except Exception as exc:
            return {
                "action": "wait",
                "thought": f"API Error after {MAX_RETRIES} retries: {exc}",
                "element_id": None,
                "text": "",
            }, 0.0

    def get_usage_stats(self) -> Dict[str, Any]:
        """Return accumulated usage statistics."""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost, 4),
        }
