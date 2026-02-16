import os
import json
import time
import asyncio
import anthropic
from typing import Dict, Any, List, Tuple

# Claude pricing per 1M tokens (as of 2024)
PRICING = {
    "claude-3-5-sonnet-20240620": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    "claude-3-sonnet-20240229": {"input": 3.00, "output": 15.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
}

# Retry configuration
MAX_RETRIES = 3
RETRY_DELAY_BASE = 2.0  # seconds
EXPONENTIAL_BACKOFF = True


class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(self, requests_per_second: float = 5.0):
        self.min_interval = 1.0 / requests_per_second
        self.last_request_time = 0.0

    def wait_if_needed(self):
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

    def _make_api_request(self, messages: List[Dict]) -> anthropic.types.Message:
        """Make API request with retry logic."""
        self.rate_limiter.wait_if_needed()

        last_exception = None
        raw_text = ""

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                    system=self.system_prompt,
                    messages=messages,
                )
                return response

            except anthropic.RateLimitError as e:
                last_exception = e
                if attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2**attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue

            except anthropic.APIConnectionError as e:
                last_exception = e
                if attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2**attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue

            except anthropic.APIStatusError as e:
                last_exception = e
                # Only retry on 5xx errors
                if e.status_code >= 500 and attempt < MAX_RETRIES - 1:
                    delay = (
                        RETRY_DELAY_BASE * (2**attempt)
                        if EXPONENTIAL_BACKOFF
                        else RETRY_DELAY_BASE
                    )
                    time.sleep(delay)
                continue

        raise last_exception

    def predict(
        self, history: List[Dict], b64_img: str, instruction: str
    ) -> Tuple[Dict[str, Any], float]:
        """
        Sends request to VLM.
        History is managed by the Agent loop (Sliding Window).

        Returns:
            Tuple of (decision dict, cost in USD)
        """
        # Build the action prompt with all available actions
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

            # Track token usage
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            cost = self._calculate_cost(input_tokens, output_tokens)

            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost += cost

            raw_text = response.content[0].text

            # Robust JSON Extraction
            json_str = raw_text.strip()

            # Handle markdown code blocks
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0].strip()
            elif "{" in json_str:
                # Extract JSON object
                start = json_str.find("{")
                end = json_str.rfind("}") + 1
                json_str = json_str[start:end]

            parsed = json.loads(json_str)

            # Normalize the response
            return {
                "thought": parsed.get("thought", ""),
                "action": parsed.get("action", "wait"),
                "element_id": parsed.get("element_id"),
                "text": parsed.get("text", ""),
            }, cost

        except json.JSONDecodeError as e:
            return {
                "action": "wait",
                "thought": f"JSON Parse Error: {e}. Raw response: {raw_text[:200] if raw_text else 'N/A'}",
                "element_id": None,
                "text": "",
            }, 0.0

        except Exception as e:
            return {
                "action": "wait",
                "thought": f"API Error after {MAX_RETRIES} retries: {e}",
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
