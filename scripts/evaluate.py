import asyncio
import json
import os
import sys
from datetime import datetime

from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent import AgentEngine, TaskResult, save_task_result
from src.config_parser import parse_args
from src.dataset import TaskDataset
from src.utils import seed_everything, setup_logger

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def calculate_metrics(results: list) -> dict:
    """Calculate benchmark metrics from results."""
    total_runs = len(results)
    successful = sum(1 for result in results if result.status == "success")
    failed = sum(1 for result in results if result.status == "failed")
    max_steps = sum(1 for result in results if result.status == "max_steps_reached")

    total_steps = sum(len(result.steps) for result in results)
    successful_steps = sum(
        sum(1 for step in result.steps if step.outcome == "success")
        for result in results
    )
    hallucinations = sum(
        sum(1 for step in result.steps if step.outcome == "hallucination")
        for result in results
    )
    ghost_clicks = sum(
        sum(1 for step in result.steps if step.outcome == "ghost_click")
        for result in results
    )
    interaction_failures = sum(
        sum(1 for step in result.steps if step.outcome == "interaction_failed")
        for result in results
    )
    invalid_actions = sum(
        sum(1 for step in result.steps if step.outcome == "invalid_action")
        for result in results
    )

    total_cost = sum(result.total_cost for result in results)

    return {
        "total_runs": total_runs,
        "success_rate": successful / total_runs if total_runs > 0 else 0,
        "successful": successful,
        "failed": failed,
        "max_steps_reached": max_steps,
        "total_steps": total_steps,
        "step_success_rate": successful_steps / total_steps if total_steps > 0 else 0,
        "successful_steps": successful_steps,
        "hallucination_count": hallucinations,
        "ghost_click_count": ghost_clicks,
        "interaction_failed_count": interaction_failures,
        "invalid_action_count": invalid_actions,
        "total_cost_usd": round(total_cost, 4),
    }


def _task_category(results: list) -> str:
    """Extract a stable category for grouped task results."""
    if not results:
        return "N/A"
    return results[0].task_category or "N/A"


def print_results_rich(metrics: dict, task_results: dict) -> None:
    """Print results using rich library."""
    console = Console()

    console.print(
        Panel.fit(
            f"[bold green]Benchmark Complete[/bold green]\n\n"
            f"Success Rate: [cyan]{metrics['success_rate']:.1%}[/cyan] "
            f"({metrics['successful']}/{metrics['total_runs']})\n"
            f"Step Success Rate: [cyan]{metrics['step_success_rate']:.1%}[/cyan]\n"
            f"Total Cost: [yellow]${metrics['total_cost_usd']:.4f}[/yellow]",
            title="Overall Results",
        )
    )

    table = Table(title="Results by Task")
    table.add_column("Task ID", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Success Rate", justify="right")
    table.add_column("Avg Steps", justify="right")
    table.add_column("Cost", justify="right", style="yellow")

    for task_id, results in task_results.items():
        task_metrics = calculate_metrics(results)
        avg_steps = sum(len(result.steps) for result in results) / len(results) if results else 0
        category = _task_category(results)

        table.add_row(
            task_id,
            category[:15],
            f"{task_metrics['success_rate']:.0%}",
            f"{avg_steps:.1f}",
            f"${task_metrics['total_cost_usd']:.4f}",
        )

    console.print(table)

    if (
        metrics["hallucination_count"] > 0
        or metrics["ghost_click_count"] > 0
        or metrics["interaction_failed_count"] > 0
        or metrics["invalid_action_count"] > 0
    ):
        console.print(
            Panel.fit(
                f"Hallucinations: [red]{metrics['hallucination_count']}[/red]\n"
                f"Ghost Clicks: [red]{metrics['ghost_click_count']}[/red]\n"
                f"Interaction Failures: [red]{metrics['interaction_failed_count']}[/red]\n"
                f"Invalid Actions: [red]{metrics['invalid_action_count']}[/red]",
                title="Issues Detected",
            )
        )


def print_results_plain(metrics: dict, task_results: dict) -> None:
    """Print results without rich library."""
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(
        f"Success Rate: {metrics['success_rate']:.1%} "
        f"({metrics['successful']}/{metrics['total_runs']})"
    )
    print(f"Step Success Rate: {metrics['step_success_rate']:.1%}")
    print(f"Total Cost: ${metrics['total_cost_usd']:.4f}")
    print(f"Hallucinations: {metrics['hallucination_count']}")
    print(f"Ghost Clicks: {metrics['ghost_click_count']}")
    print(f"Interaction Failures: {metrics['interaction_failed_count']}")
    print(f"Invalid Actions: {metrics['invalid_action_count']}")

    print("\n" + "-" * 60)
    print("Results by Task:")
    print("-" * 60)

    for task_id, results in task_results.items():
        task_metrics = calculate_metrics(results)
        avg_steps = sum(len(result.steps) for result in results) / len(results) if results else 0
        category = _task_category(results)
        print(
            f"  {task_id} ({category}): {task_metrics['success_rate']:.0%} success, "
            f"{avg_steps:.1f} avg steps, ${task_metrics['total_cost_usd']:.4f}"
        )

    print("=" * 60)


async def main() -> None:
    load_dotenv()
    config = parse_args()
    seed_everything(config["experiment"]["seed"])
    logger = setup_logger("Benchmark", config["experiment"]["save_dir"])

    dataset = TaskDataset()
    runs_per_task = config["benchmark"]["runs_per_task"]

    all_results = []
    task_results = {}

    logger.info(
        f"Starting Benchmark: {len(dataset)} tasks x {runs_per_task} runs = "
        f"{len(dataset) * runs_per_task} total runs"
    )

    if RICH_AVAILABLE:
        console = Console()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            benchmark_task = progress.add_task(
                "Running benchmark...", total=len(dataset) * runs_per_task
            )

            for index in range(len(dataset)):
                task = dataset[index]
                task_results[task.id] = []

                for run in range(runs_per_task):
                    progress.update(
                        benchmark_task,
                        description=f"Task {task.id} (Run {run + 1}/{runs_per_task})",
                    )
                    logger.info(
                        f"Running Task {task.id} - Run {run + 1}/{runs_per_task}: "
                        f"{task.instruction}"
                    )

                    engine = AgentEngine(config, logger)
                    try:
                        result = await engine.run(task)
                        all_results.append(result)
                        task_results[task.id].append(result)

                        save_task_result(result, config["experiment"]["save_dir"])
                        logger.info(
                            f"Task {task.id} Run {run + 1}: {result.status} "
                            f"in {len(result.steps)} steps (${result.total_cost:.4f})"
                        )
                    except Exception as exc:
                        logger.error(
                            f"Task {task.id} Run {run + 1} Failed with exception: {exc}"
                        )
                        error_result = TaskResult(
                            task_id=task.id,
                            task_instruction=task.instruction,
                            task_category=task.category,
                            status="failed",
                            error=str(exc),
                            start_time=datetime.now().isoformat(),
                            end_time=datetime.now().isoformat(),
                        )
                        all_results.append(error_result)
                        task_results[task.id].append(error_result)

                    progress.advance(benchmark_task)
    else:
        total_runs = len(dataset) * runs_per_task
        current_run = 0

        for index in range(len(dataset)):
            task = dataset[index]
            task_results[task.id] = []

            for run in range(runs_per_task):
                current_run += 1
                print(f"\n[{current_run}/{total_runs}] Task {task.id} - Run {run + 1}/{runs_per_task}")
                logger.info(
                    f"Running Task {task.id} - Run {run + 1}/{runs_per_task}: "
                    f"{task.instruction}"
                )

                engine = AgentEngine(config, logger)
                try:
                    result = await engine.run(task)
                    all_results.append(result)
                    task_results[task.id].append(result)

                    save_task_result(result, config["experiment"]["save_dir"])
                    logger.info(
                        f"Task {task.id} Run {run + 1}: {result.status} "
                        f"in {len(result.steps)} steps (${result.total_cost:.4f})"
                    )
                except Exception as exc:
                    logger.error(
                        f"Task {task.id} Run {run + 1} Failed with exception: {exc}"
                    )
                    error_result = TaskResult(
                        task_id=task.id,
                        task_instruction=task.instruction,
                        task_category=task.category,
                        status="failed",
                        error=str(exc),
                        start_time=datetime.now().isoformat(),
                        end_time=datetime.now().isoformat(),
                    )
                    all_results.append(error_result)
                    task_results[task.id].append(error_result)

    metrics = calculate_metrics(all_results)

    if RICH_AVAILABLE:
        print_results_rich(metrics, task_results)
    else:
        print_results_plain(metrics, task_results)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "runs_per_task": runs_per_task,
            "max_steps": config["agent"]["max_steps"],
            "model": config["model"]["name"],
        },
        "metrics": metrics,
        "task_summaries": {
            task_id: {
                "category": _task_category(results),
                "success_rate": calculate_metrics(results)["success_rate"],
                "runs": [
                    {
                        "status": result.status,
                        "steps": len(result.steps),
                        "cost": result.total_cost,
                    }
                    for result in results
                ],
            }
            for task_id, results in task_results.items()
        },
    }

    summary_path = os.path.join(
        config["experiment"]["save_dir"],
        f"benchmark_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=2)

    logger.info(f"Benchmark summary saved to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
