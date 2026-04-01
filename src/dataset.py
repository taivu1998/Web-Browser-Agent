from dataclasses import dataclass
from typing import List
from urllib.parse import urlparse

ALLOWED_TASK_CATEGORIES = {"Retrieval", "Navigation", "Form"}


@dataclass
class Task:
    id: str
    category: str
    instruction: str
    url: str


class TaskDataset:
    """
    Lightweight benchmark dataset for evaluation tasks.
    """

    def __init__(self):
        self.tasks = [
            Task(
                "t1",
                "Retrieval",
                "Find the cheapest flight on Kayak from SFO to JFK.",
                "https://www.kayak.com",
            ),
            Task(
                "t2",
                "Navigation",
                "Go to Reddit, search 'LocalLLaMA', and sort by Top.",
                "https://www.reddit.com",
            ),
            Task(
                "t3",
                "Form",
                "Log into the banking demo by choosing Customer Login and selecting any customer.",
                "https://www.globalsqa.com/angularJs-protractor/BankingProject/#/login",
            ),
        ]
        self.validate()

    def validate(self) -> None:
        """Validate basic dataset integrity before benchmark runs."""
        seen_ids = set()
        for task in self.tasks:
            if not task.id:
                raise ValueError("Task id must be non-empty")
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task id detected: {task.id}")
            seen_ids.add(task.id)

            if task.category not in ALLOWED_TASK_CATEGORIES:
                raise ValueError(
                    f"Invalid task category for {task.id}: {task.category!r}"
                )
            if not task.instruction.strip():
                raise ValueError(f"Task instruction must be non-empty for {task.id}")
            if not task.url.strip():
                raise ValueError(f"Task url must be non-empty for {task.id}")

            parsed = urlparse(task.url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Task url must be valid for {task.id}: {task.url!r}")

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, idx: int) -> Task:
        return self.tasks[idx]
