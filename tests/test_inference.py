import unittest

from scripts.inference import RichAgentLogger, get_outcome_color


class InferenceTests(unittest.TestCase):
    def test_new_failure_outcomes_are_rendered_as_errors(self):
        self.assertEqual(get_outcome_color("interaction_failed"), "red")
        self.assertEqual(get_outcome_color("invalid_action"), "red")
        self.assertEqual(get_outcome_color("ghost_click"), "orange3")

    def test_rich_logger_exposes_completion_method(self):
        logger = RichAgentLogger()
        self.assertTrue(hasattr(logger, "log_completion"))
        logger.log_completion("success", 1, 0.1)


if __name__ == "__main__":
    unittest.main()
