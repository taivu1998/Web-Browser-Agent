import asyncio
import sys
import os
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_parser import parse_args
from src.agent import AgentEngine, save_task_result
from src.utils import setup_logger, seed_everything
from src.dataset import Task

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.live import Live
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class RichAgentLogger:
    """Custom logger that displays agent progress with rich formatting."""

    def __init__(self):
        self.console = Console()
        self.steps = []

    def log_step(
        self, step: int, thought: str, action: str, element_id, text: str, outcome: str
    ):
        self.steps.append(
            {
                "step": step,
                "thought": thought,
                "action": action,
                "element_id": element_id,
                "text": text,
                "outcome": outcome,
            }
        )
        self._display()

    def _display(self):
        if not self.steps:
            return

        latest = self.steps[-1]

        color = get_outcome_color(latest["outcome"])

        action_str = f"{latest['action']}"
        if latest["element_id"]:
            action_str += f" #{latest['element_id']}"
        if latest["text"]:
            action_str += f" '{latest['text'][:30]}'"

        self.console.print(
            Panel(
                f"[bold]Thought:[/bold] {latest['thought']}\n\n"
                f"[bold]Action:[/bold] [{color}]{action_str}[/{color}]\n"
                f"[bold]Outcome:[/bold] [{color}]{latest['outcome']}[/{color}]",
                title=f"Step {latest['step']}",
                border_style=color,
            )
        )

    def log_completion(self, status: str, total_steps: int, total_cost: float):
        status_color = "green" if status == "success" else "red"
        self.console.print(
            Panel(
                f"[bold]Status:[/bold] [{status_color}]{status.upper()}[/{status_color}]\n"
                f"[bold]Total Steps:[/bold] {total_steps}\n"
                f"[bold]Total Cost:[/bold] ${total_cost:.4f}",
                title="Task Complete",
                border_style=status_color,
            )
        )


def get_outcome_color(outcome: str) -> str:
    """Map agent outcomes to terminal colors for manual debugging."""
    outcome_colors = {
        "success": "green",
        "pending": "yellow",
        "failed": "red",
        "hallucination": "red",
        "ghost_click": "orange3",
        "interaction_failed": "red",
        "invalid_action": "red",
    }
    return outcome_colors.get(outcome, "white")


async def main():
    load_dotenv()
    config = parse_args()
    seed_everything(config["experiment"]["seed"])

    logger = setup_logger("Inference", config["experiment"]["save_dir"])

    # Construct task from CLI args
    task_instruction = config.get("runtime_task")
    if not task_instruction:
        if RICH_AVAILABLE:
            Console().print("[red]Error: No task provided. Use --task[/red]")
        else:
            print("Error: No task provided. Use --task")
        logger.error("No task provided. Use --task")
        return

    # Get starting URL from CLI args or use default
    start_url = config.get("runtime_url", "https://www.google.com")

    task = Task(id="demo", category="demo", instruction=task_instruction, url=start_url)

    if RICH_AVAILABLE:
        console = Console()
        console.print(
            Panel(
                f"[bold]Task:[/bold] {task_instruction}\n"
                f"[bold]Starting URL:[/bold] {start_url}",
                title="Visual Agent SoM",
                border_style="blue",
            )
        )

    engine = AgentEngine(config, logger)
    result = await engine.run(task)

    # Save result
    result_path = save_task_result(result, config["experiment"]["save_dir"])

    if RICH_AVAILABLE:
        rich_logger = RichAgentLogger()
        for step in result.steps:
            rich_logger.log_step(
                step.step,
                step.thought,
                step.action,
                step.target_element_id,
                step.text or "",
                step.outcome,
            )
        rich_logger.log_completion(result.status, len(result.steps), result.total_cost)
        console.print(f"\n[dim]Results saved to: {result_path}[/dim]")
    else:
        print(f"\n{'=' * 60}")
        print(f"Task: {task_instruction}")
        print(f"Status: {result.status}")
        print(f"Steps: {len(result.steps)}")
        print(f"Cost: ${result.total_cost:.4f}")
        print(f"Results saved to: {result_path}")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
