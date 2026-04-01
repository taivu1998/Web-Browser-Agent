import unittest

from scripts.evaluate import _task_category, calculate_metrics
from src.agent import StepResult, TaskResult


class EvaluateTests(unittest.TestCase):
    def test_metrics_include_new_failure_categories(self):
        result = TaskResult(
            task_id="t1",
            task_instruction="task",
            task_category="Navigation",
            status="failed",
            steps=[
                StepResult(
                    step=1,
                    thought="x",
                    action="click",
                    target_element_id=1,
                    text="",
                    outcome="hallucination",
                    url_before="a",
                    url_after="a",
                ),
                StepResult(
                    step=2,
                    thought="y",
                    action="click",
                    target_element_id=2,
                    text="",
                    outcome="interaction_failed",
                    url_before="a",
                    url_after="a",
                ),
                StepResult(
                    step=3,
                    thought="z",
                    action="custom",
                    target_element_id=None,
                    text="",
                    outcome="invalid_action",
                    url_before="a",
                    url_after="a",
                ),
            ],
        )
        metrics = calculate_metrics([result])
        self.assertEqual(metrics["hallucination_count"], 1)
        self.assertEqual(metrics["interaction_failed_count"], 1)
        self.assertEqual(metrics["invalid_action_count"], 1)

    def test_task_category_uses_task_result_category(self):
        result = TaskResult(
            task_id="t2",
            task_instruction="Find something",
            task_category="Retrieval",
            status="success",
        )
        self.assertEqual(_task_category([result]), "Retrieval")


if __name__ == "__main__":
    unittest.main()
