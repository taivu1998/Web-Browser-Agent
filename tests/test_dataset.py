import unittest

from src.dataset import Task, TaskDataset


class DatasetTests(unittest.TestCase):
    def test_dataset_validates_default_tasks(self):
        dataset = TaskDataset()
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[2].category, "Form")
        self.assertIn("banking demo", dataset[2].instruction.lower())

    def test_dataset_rejects_duplicate_ids(self):
        dataset = TaskDataset()
        dataset.tasks.append(
            Task(
                id="t1",
                category="Navigation",
                instruction="Duplicate",
                url="https://example.com",
            )
        )
        with self.assertRaises(ValueError):
            dataset.validate()


if __name__ == "__main__":
    unittest.main()
