import asyncio
import sys
import os
import json
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config_parser import parse_args
from src.agent import AgentEngine, TaskResult, save_task_result
from src.dataset import TaskDataset
from src.utils import setup_logger, seed_everything

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def calculate_metrics(results: list) -> dict:
    """Calculate benchmark metrics from results."""
    total_runs = len(results)
    successful = sum(1 for r in results if r.status == "success")
    failed = sum(1 for r in results if r.status == "failed")
    max_steps = sum(1 for r in results if r.status == "max_steps_reached")

    # Step-level metrics
    total_steps = sum(len(r.steps) for r in results)
    successful_steps = sum(
        sum(1 for s in r.steps if s.outcome == "success")
        for r in results
    )
    hallucinations = sum(
        sum(1 for s in r.steps if s.outcome == "hallucination")
        for r in results
    )
    ghost_clicks = sum(
        sum(1 for s in r.steps if s.outcome == "ghost_click")
        for r in results
    )

    total_cost = sum(r.total_cost for r in results)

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
        "total_cost_usd": round(total_cost, 4)
    }


def print_results_rich(metrics: dict, task_results: dict):
    """Print results using rich library."""
    console = Console()

    # Overall metrics
    console.print(Panel.fit(
        f"[bold green]Benchmark Complete[/bold green]\n\n"
        f"Success Rate: [cyan]{metrics['success_rate']:.1%}[/cyan] ({metrics['successful']}/{metrics['total_runs']})\n"
        f"Step Success Rate: [cyan]{metrics['step_success_rate']:.1%}[/cyan]\n"
        f"Total Cost: [yellow]${metrics['total_cost_usd']:.4f}[/yellow]",
        title="Overall Results"
    ))

    # Per-task table
    table = Table(title="Results by Task")
    table.add_column("Task ID", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Success Rate", justify="right")
    table.add_column("Avg Steps", justify="right")
    table.add_column("Cost", justify="right", style="yellow")

    for task_id, results in task_results.items():
        task_metrics = calculate_metrics(results)
        avg_steps = sum(len(r.steps) for r in results) / len(results) if results else 0
        category = results[0].task_instruction.split()[0] if results else "N/A"

        table.add_row(
            task_id,
            category[:15],
            f"{task_metrics['success_rate']:.0%}",
            f"{avg_steps:.1f}",
            f"${task_metrics['total_cost_usd']:.4f}"
        )

    console.print(table)

    # Issues summary
    if metrics['hallucination_count'] > 0 or metrics['ghost_click_count'] > 0:
        console.print(Panel.fit(
            f"Hallucinations: [red]{metrics['hallucination_count']}[/red]\n"
            f"Ghost Clicks: [red]{metrics['ghost_click_count']}[/red]",
            title="Issues Detected"
        ))


def print_results_plain(metrics: dict, task_results: dict):
    """Print results without rich library."""
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Success Rate: {metrics['success_rate']:.1%} ({metrics['successful']}/{metrics['total_runs']})")
    print(f"Step Success Rate: {metrics['step_success_rate']:.1%}")
    print(f"Total Cost: ${metrics['total_cost_usd']:.4f}")
    print(f"Hallucinations: {metrics['hallucination_count']}")
    print(f"Ghost Clicks: {metrics['ghost_click_count']}")

    print("\n" + "-" * 60)
    print("Results by Task:")
    print("-" * 60)

    for task_id, results in task_results.items():
        task_metrics = calculate_metrics(results)
        avg_steps = sum(len(r.steps) for r in results) / len(results) if results else 0
        print(f"  {task_id}: {task_metrics['success_rate']:.0%} success, {avg_steps:.1f} avg steps, ${task_metrics['total_cost_usd']:.4f}")

    print("=" * 60)


async def main():
    load_dotenv()
    config = parse_args()
    seed_everything(config['experiment']['seed'])
    logger = setup_logger("Benchmark", config['experiment']['save_dir'])

    dataset = TaskDataset()
    runs_per_task = config.config.get('benchmark', {}).get('runs_per_task', 3)

    all_results = []
    task_results = {}  # Group results by task

    logger.info(f"Starting Benchmark: {len(dataset)} tasks x {runs_per_task} runs = {len(dataset) * runs_per_task} total runs")

    if RICH_AVAILABLE:
        console = Console()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            benchmark_task = progress.add_task("Running benchmark...", total=len(dataset) * runs_per_task)

            for i in range(len(dataset)):
                task = dataset[i]
                task_results[task.id] = []

                for run in range(runs_per_task):
                    progress.update(benchmark_task, description=f"Task {task.id} (Run {run + 1}/{runs_per_task})")
                    logger.info(f"Running Task {task.id} - Run {run + 1}/{runs_per_task}: {task.instruction}")

                    engine = AgentEngine(config, logger)
                    try:
                        result = await engine.run(task)
                        all_results.append(result)
                        task_results[task.id].append(result)

                        # Save individual result
                        save_task_result(result, config['experiment']['save_dir'])

                        logger.info(f"Task {task.id} Run {run + 1}: {result.status} in {len(result.steps)} steps (${result.total_cost:.4f})")

                    except Exception as e:
                        logger.error(f"Task {task.id} Run {run + 1} Failed with exception: {e}")
                        error_result = TaskResult(
                            task_id=task.id,
                            task_instruction=task.instruction,
                            status="failed",
                            error=str(e),
                            start_time=datetime.now().isoformat(),
                            end_time=datetime.now().isoformat()
                        )
                        all_results.append(error_result)
                        task_results[task.id].append(error_result)

                    progress.advance(benchmark_task)
    else:
        # Plain progress without rich
        total_runs = len(dataset) * runs_per_task
        current_run = 0

        for i in range(len(dataset)):
            task = dataset[i]
            task_results[task.id] = []

            for run in range(runs_per_task):
                current_run += 1
                print(f"\n[{current_run}/{total_runs}] Task {task.id} - Run {run + 1}/{runs_per_task}")
                logger.info(f"Running Task {task.id} - Run {run + 1}/{runs_per_task}: {task.instruction}")

                engine = AgentEngine(config, logger)
                try:
                    result = await engine.run(task)
                    all_results.append(result)
                    task_results[task.id].append(result)

                    save_task_result(result, config['experiment']['save_dir'])
                    logger.info(f"Task {task.id} Run {run + 1}: {result.status} in {len(result.steps)} steps (${result.total_cost:.4f})")

                except Exception as e:
                    logger.error(f"Task {task.id} Run {run + 1} Failed with exception: {e}")
                    error_result = TaskResult(
                        task_id=task.id,
                        task_instruction=task.instruction,
                        status="failed",
                        error=str(e),
                        start_time=datetime.now().isoformat(),
                        end_time=datetime.now().isoformat()
                    )
                    all_results.append(error_result)
                    task_results[task.id].append(error_result)

    # Calculate and display metrics
    metrics = calculate_metrics(all_results)

    if RICH_AVAILABLE:
        print_results_rich(metrics, task_results)
    else:
        print_results_plain(metrics, task_results)

    # Save summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "runs_per_task": runs_per_task,
            "max_steps": config['agent']['max_steps'],
            "model": config['model']['name']
        },
        "metrics": metrics,
        "task_summaries": {
            task_id: {
                "success_rate": calculate_metrics(results)['success_rate'],
                "runs": [{"status": r.status, "steps": len(r.steps), "cost": r.total_cost} for r in results]
            }
            for task_id, results in task_results.items()
        }
    }

    summary_path = os.path.join(config['experiment']['save_dir'], f"benchmark_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Benchmark summary saved to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
