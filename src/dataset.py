from dataclasses import dataclass
from typing import List

@dataclass
class Task:
    id: str
    category: str
    instruction: str
    url: str

class TaskDataset:
    """
    Simulates a Dataset loader. 
    Hosts the Mind2Web taxonomy tasks for evaluation.
    """
    def __init__(self):
        self.tasks = [
            Task("t1", "Retrieval", "Find the cheapest flight on Kayak from SFO to JFK.", "https://www.kayak.com"),
            Task("t2", "Navigation", "Go to Reddit, search 'LocalLLaMA', sort by Top.", "https://www.reddit.com"),
            Task("t3", "Form", "Fill out a contact form with dummy data.", "https://www.globalsqa.com/angularJs-protractor/BankingProject/#/login")
        ]

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, idx):
        return self.tasks[idx]