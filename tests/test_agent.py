import logging
import unittest
from unittest.mock import patch

from src.agent import ActionExecutionResult, AgentEngine, StepResult


class AgentEngineTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "experiment": {"save_dir": "logs"},
            "model": {
                "name": "claude-3-5-sonnet-20241022",
                "system_prompt": "system",
                "max_tokens": 256,
                "temperature": 0.0,
            },
            "browser": {
                "headless": True,
                "viewport": {"width": 1280, "height": 720},
                "screenshot": {"max_dimension": 1024, "quality": 70},
            },
            "agent": {
                "max_steps": 3,
                "history_window": 1,
                "verification": {"enabled": True, "pixel_threshold": 0.01},
            },
            "benchmark": {"runs_per_task": 1},
        }
        self.logger = logging.getLogger("agent-tests")
        self.logger.handlers = []

    @patch("src.agent.VLMClient")
    def test_missing_element_is_classified_as_hallucination(self, vlm_cls):
        vlm_cls.return_value = object()
        engine = AgentEngine(self.config, self.logger)
        step = StepResult(
            step=1,
            thought="thought",
            action="click",
            target_element_id=5,
            text="",
            outcome="pending",
            url_before="a",
            url_after="a",
        )
        engine._record_execution_failure(
            step,
            ActionExecutionResult(
                ok=False,
                status="missing_element",
                message="missing",
                element_id=5,
                element_found=False,
            ),
            thought="thought",
            action="click",
            elem_id=5,
            text="",
        )

        self.assertEqual(step.outcome, "hallucination")
        self.assertEqual(len(engine.step_results), 1)
        self.assertIn("System Error:", engine.history[0]["content"])

    @patch("src.agent.VLMClient")
    def test_only_interaction_actions_require_visible_change(self, vlm_cls):
        vlm_cls.return_value = object()
        engine = AgentEngine(self.config, self.logger)
        self.assertTrue(engine._requires_verifiable_effect("click"))
        self.assertTrue(engine._requires_verifiable_effect("scroll_down"))
        self.assertTrue(engine._requires_verifiable_effect("scroll_up"))
        self.assertFalse(engine._requires_verifiable_effect("wait"))


if __name__ == "__main__":
    unittest.main()
