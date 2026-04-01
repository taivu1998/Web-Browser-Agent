import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from playwright.async_api import (
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from src.dataset import Task
from src.model import VLMClient
from src.utils import calculate_pixel_diff, encode_image, save_screenshot

# Common User-Agent to avoid bot detection
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# JavaScript for Hybrid SoM: Visual Overlay + DOM Tagging
# The script clears its own previous tags before assigning fresh ids.
SOM_JS = """
() => {
    document.querySelectorAll('.som-overlay').forEach((overlay) => overlay.remove());
    document.querySelectorAll('[data-agent-tagged="true"]').forEach((el) => {
        el.removeAttribute('data-agent-id');
        el.removeAttribute('data-agent-tagged');
    });

    const selectors = [
        'button', 'a', 'input', 'textarea', 'select',
        '[role="button"]', '[role="link"]', '[role="textbox"]', '[role="menuitem"]',
        '[role="tab"]', '[role="checkbox"]', '[role="radio"]', '[role="combobox"]',
        '[onclick]', '[tabindex]:not([tabindex="-1"])',
        'label[for]', 'summary'
    ];

    const elements = document.querySelectorAll(selectors.join(', '));
    let counter = 0;
    const elementMap = [];

    elements.forEach((el) => {
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);
        const visible = (
            rect.width > 5 &&
            rect.height > 5 &&
            style.visibility !== 'hidden' &&
            style.display !== 'none' &&
            style.opacity !== '0' &&
            rect.bottom > 0 &&
            rect.top < window.innerHeight &&
            rect.right > 0 &&
            rect.left < window.innerWidth
        );

        if (!visible) {
            return;
        }

        counter += 1;
        el.setAttribute('data-agent-id', String(counter));
        el.setAttribute('data-agent-tagged', 'true');

        const overlay = document.createElement('div');
        overlay.className = 'som-overlay';
        overlay.textContent = String(counter);
        overlay.style.cssText = `
            position: absolute;
            left: ${rect.left + window.scrollX}px;
            top: ${rect.top + window.scrollY}px;
            width: ${Math.min(rect.width, 30)}px;
            height: ${Math.min(rect.height, 20)}px;
            border: 2px solid red;
            background: rgba(255, 255, 0, 0.7);
            color: black;
            font-size: 12px;
            font-weight: bold;
            z-index: 2147483647;
            pointer-events: none;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: Arial, sans-serif;
        `;
        document.body.appendChild(overlay);

        elementMap.push({
            id: counter,
            tag: el.tagName.toLowerCase(),
            text: (el.textContent || '').trim().slice(0, 50),
            type: el.type || el.getAttribute('role') || '',
            bounds: {
                x: rect.left + window.scrollX,
                y: rect.top + window.scrollY,
                width: rect.width,
                height: rect.height
            }
        });
    });

    return { count: counter, elements: elementMap };
}
"""

VERIFICATION_SENSITIVE_ACTIONS = {
    "click",
    "type",
    "press_enter",
    "navigate",
    "back",
    "scroll_down",
    "scroll_up",
}


@dataclass
class ActionExecutionResult:
    """Structured action execution result for accurate failure handling."""

    ok: bool
    status: str
    message: str = ""
    element_id: Optional[int] = None
    element_found: Optional[bool] = None
    interactable: Optional[bool] = None


@dataclass
class StepResult:
    """Records details of a single agent step."""

    step: int
    thought: str
    action: str
    target_element_id: Optional[int]
    text: Optional[str]
    outcome: str
    url_before: str
    url_after: str
    screenshot_file: Optional[str] = None
    verification_screenshot_file: Optional[str] = None
    pixel_diff: Optional[float] = None
    execution_status: Optional[str] = None
    error_message: Optional[str] = None
    cost: float = 0.0


@dataclass
class TaskResult:
    """Records the complete result of a task run."""

    task_id: str
    task_instruction: str
    status: str
    task_category: str = ""
    steps: List[StepResult] = field(default_factory=list)
    total_cost: float = 0.0
    start_time: str = ""
    end_time: str = ""
    error: Optional[str] = None
    console_errors: List[str] = field(default_factory=list)


class AgentEngine:
    """
    The Core Loop: Observe -> Thought -> Action -> Verification.
    Uses Async Playwright for production-grade performance.

    Features:
    - User-Agent spoofing to avoid bot detection
    - Set-of-Mark (SoM) visual grounding
    - Verify-Act-Verify self-correction loop
    - Comprehensive action space (click, type, scroll, press_enter, wait, navigate, done)
    - Detailed step logging with screenshots
    """

    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.brain = VLMClient(config)
        self.history: List[Dict[str, Any]] = []
        self.step_results: List[StepResult] = []

    def _get_screenshot_config(self) -> Tuple[int, int]:
        """Extract screenshot config values safely."""
        try:
            max_dim = self.config["browser"]["screenshot"]["max_dimension"]
            quality = self.config["browser"]["screenshot"]["quality"]
        except (KeyError, TypeError):
            max_dim = 1024
            quality = 70
        return max_dim, quality

    async def run(self, task: Task) -> TaskResult:
        """
        Execute a web navigation task.

        Returns:
            TaskResult with full execution details
        """
        result = TaskResult(
            task_id=task.id,
            task_instruction=task.instruction,
            task_category=task.category,
            status="in_progress",
            start_time=datetime.now().isoformat(),
        )

        self.history = []
        self.step_results = []
        console_errors: List[str] = []

        async with async_playwright() as playwright_instance:
            try:
                browser = await playwright_instance.chromium.launch(
                    headless=self.config["browser"]["headless"]
                )
            except Exception as exc:
                self.logger.error(f"Failed to launch browser: {exc}")
                result.status = "failed"
                result.error = f"Browser launch failed: {str(exc)}"
                result.end_time = datetime.now().isoformat()
                return result

            try:
                context = await browser.new_context(
                    viewport=self.config["browser"]["viewport"],
                    user_agent=USER_AGENT,
                )
                page = await context.new_page()

                def handle_console(msg):
                    if msg.type == "error":
                        console_errors.append(msg.text)
                        self.logger.warning(f"Console error: {msg.text}")

                page.on("console", handle_console)
            except Exception as exc:
                self.logger.error(f"Failed to create browser context: {exc}")
                result.status = "failed"
                result.error = f"Browser context failed: {str(exc)}"
                result.end_time = datetime.now().isoformat()
                await browser.close()
                return result

            log_dir = self.config["experiment"]["save_dir"]
            screenshot_dir = os.path.join(
                log_dir,
                f"screenshots_{task.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            )
            os.makedirs(screenshot_dir, exist_ok=True)

            self.logger.info(f"Starting Task: {task.instruction}")

            try:
                await page.goto(task.url, timeout=30000)
                await page.wait_for_load_state("domcontentloaded")
            except Exception as exc:
                self.logger.error(f"Failed to load initial URL: {exc}")
                result.status = "failed"
                result.error = f"Navigation failed: {str(exc)}"
                result.end_time = datetime.now().isoformat()
                await browser.close()
                return result

            step = 0
            max_dim, quality = self._get_screenshot_config()

            while step < self.config["agent"]["max_steps"]:
                step += 1
                url_before = page.url

                try:
                    som_result = await page.evaluate(SOM_JS)
                    if isinstance(som_result, dict):
                        element_count = som_result.get("count", 0)
                    else:
                        element_count = int(som_result)
                    self.logger.info(
                        f"Step {step}: Found {element_count} interactive elements"
                    )
                except Exception as exc:
                    self.logger.warning(f"SoM injection failed: {exc}")
                    element_count = 0

                await asyncio.sleep(0.3)

                screenshot = await page.screenshot(format="jpeg", quality=quality)
                screenshot_file = os.path.join(screenshot_dir, f"step_{step:02d}.jpg")
                save_screenshot(screenshot, screenshot_file)

                b64_img = encode_image(screenshot, max_dim=max_dim, quality=quality)

                history_window = self.config["agent"].get("history_window", 3)
                recent_history = self._build_sliding_history(history_window)

                decision, api_cost = self.brain.predict(
                    recent_history, b64_img, task.instruction
                )
                result.total_cost += api_cost

                thought = decision.get("thought", "No thought provided")
                action = decision.get("action", "wait")
                elem_id = decision.get("element_id")
                text = decision.get("text", "")

                self.logger.info(f"Step {step} Thought: {thought}")
                self.logger.info(
                    f"Step {step} Action: {action} (element_id={elem_id}, text={text})"
                )

                step_result = StepResult(
                    step=step,
                    thought=thought,
                    action=action,
                    target_element_id=elem_id,
                    text=text,
                    outcome="pending",
                    url_before=url_before,
                    url_after=url_before,
                    screenshot_file=screenshot_file,
                    cost=api_cost,
                )

                if action == "done":
                    step_result.outcome = "success"
                    step_result.execution_status = "done"
                    self.step_results.append(step_result)
                    self.logger.info("Agent signaled task completion.")
                    result.status = "success"
                    break

                execution_result = await self._execute_action(page, action, elem_id, text)
                step_result.execution_status = execution_result.status

                if not execution_result.ok:
                    step_result.error_message = execution_result.message
                    self._record_execution_failure(
                        step_result, execution_result, thought, action, elem_id, text
                    )
                    continue

                await asyncio.sleep(1.5)

                url_after = page.url
                step_result.url_after = url_after

                if self.config["agent"]["verification"]["enabled"]:
                    new_screenshot = await page.screenshot(
                        format="jpeg", quality=quality
                    )
                    verify_screenshot_file = os.path.join(
                        screenshot_dir, f"step_{step:02d}_verify.jpg"
                    )
                    save_screenshot(new_screenshot, verify_screenshot_file)

                    pixel_diff = calculate_pixel_diff(screenshot, new_screenshot)
                    url_changed = url_before != url_after
                    threshold = self.config["agent"]["verification"]["pixel_threshold"]

                    step_result.verification_screenshot_file = verify_screenshot_file
                    step_result.pixel_diff = pixel_diff

                    if (
                        self._requires_verifiable_effect(action)
                        and pixel_diff < threshold
                        and not url_changed
                    ):
                        failure_message = (
                            "Action had no visible effect. The element may be disabled "
                            "or the click missed. Try a different element or approach."
                        )
                        step_result.outcome = "ghost_click"
                        step_result.execution_status = "ghost_click"
                        step_result.error_message = failure_message
                        self.logger.warning(
                            "Ghost Click detected "
                            f"(pixel_diff={pixel_diff:.4f}, action={action})."
                        )
                        self._add_error_to_history(failure_message)
                        self.step_results.append(step_result)
                        self._add_step_to_history(
                            thought,
                            action,
                            elem_id,
                            text,
                            success=False,
                            result_summary=failure_message,
                        )
                        continue

                    self.logger.info(
                        "Verification passed "
                        f"(pixel_diff={pixel_diff:.4f}, url_changed={url_changed})"
                    )

                step_result.outcome = "success"
                self.step_results.append(step_result)
                self._add_step_to_history(
                    thought,
                    action,
                    elem_id,
                    text,
                    success=True,
                    result_summary="Action succeeded.",
                )

            if step >= self.config["agent"]["max_steps"] and result.status != "success":
                result.status = "max_steps_reached"
                self.logger.warning(
                    f"Reached maximum steps ({self.config['agent']['max_steps']})"
                )

            await browser.close()

        result.steps = self.step_results
        result.end_time = datetime.now().isoformat()
        result.console_errors = console_errors

        return result

    def _requires_verifiable_effect(self, action: str) -> bool:
        """Only some actions should be treated as ghost-click candidates."""
        return action in VERIFICATION_SENSITIVE_ACTIONS

    def _record_execution_failure(
        self,
        step_result: StepResult,
        execution_result: ActionExecutionResult,
        thought: str,
        action: str,
        elem_id: Optional[int],
        text: str,
    ) -> None:
        """Map structured execution failures to step outcomes and history feedback."""
        if execution_result.status == "missing_element":
            step_result.outcome = "hallucination"
            feedback = (
                f"Element ID {elem_id} does not exist on the current page. "
                "Choose a different element."
            )
            self.logger.warning(
                f"Hallucination: Element ID {elem_id} not found on the page."
            )
        elif execution_result.status == "invalid_action":
            step_result.outcome = "invalid_action"
            feedback = (
                execution_result.message
                or "The proposed action was invalid or missing required parameters."
            )
            self.logger.warning(f"Invalid action proposed: {feedback}")
        else:
            step_result.outcome = "interaction_failed"
            feedback = (
                "Browser could not complete the action: "
                f"{execution_result.message or execution_result.status}. "
                "Try a different approach."
            )
            self.logger.warning(f"Interaction failed: {feedback}")

        self._add_error_to_history(feedback)
        self.step_results.append(step_result)
        self._add_step_to_history(
            thought,
            action,
            elem_id,
            text,
            success=False,
            result_summary=execution_result.message or execution_result.status,
        )

    async def _lookup_locator(self, page, elem_id: Optional[int]):
        """Return the first locator and its count for a tagged element."""
        if elem_id is None:
            return None, 0
        locator = page.locator(f'[data-agent-id="{elem_id}"]')
        count = await locator.count()
        return locator, count

    async def _execute_action(
        self, page, action: str, elem_id: Optional[int], text: str
    ) -> ActionExecutionResult:
        """
        Execute the specified action on the page and return a structured result.
        """
        try:
            if action == "click":
                if elem_id is None:
                    return ActionExecutionResult(
                        ok=False,
                        status="invalid_action",
                        message="Click actions require element_id.",
                    )

                locator, count = await self._lookup_locator(page, elem_id)
                if count == 0:
                    return ActionExecutionResult(
                        ok=False,
                        status="missing_element",
                        message=f"Element #{elem_id} was not found.",
                        element_id=elem_id,
                        element_found=False,
                    )

                try:
                    await locator.first.click(timeout=5000)
                    return ActionExecutionResult(
                        ok=True,
                        status="success",
                        message=f"Clicked element #{elem_id}.",
                        element_id=elem_id,
                        element_found=True,
                        interactable=True,
                    )
                except PlaywrightTimeoutError as exc:
                    return ActionExecutionResult(
                        ok=False,
                        status="timeout",
                        message=str(exc),
                        element_id=elem_id,
                        element_found=True,
                        interactable=False,
                    )
                except PlaywrightError as exc:
                    return ActionExecutionResult(
                        ok=False,
                        status="interaction_error",
                        message=str(exc),
                        element_id=elem_id,
                        element_found=True,
                        interactable=False,
                    )

            if action == "type":
                if not text:
                    return ActionExecutionResult(
                        ok=False,
                        status="invalid_action",
                        message="Type actions require non-empty text.",
                        element_id=elem_id,
                    )

                if elem_id is not None:
                    locator, count = await self._lookup_locator(page, elem_id)
                    if count == 0:
                        return ActionExecutionResult(
                            ok=False,
                            status="missing_element",
                            message=f"Element #{elem_id} was not found.",
                            element_id=elem_id,
                            element_found=False,
                        )

                    try:
                        await locator.first.click(timeout=5000)
                        await asyncio.sleep(0.3)
                    except PlaywrightTimeoutError as exc:
                        return ActionExecutionResult(
                            ok=False,
                            status="timeout",
                            message=str(exc),
                            element_id=elem_id,
                            element_found=True,
                            interactable=False,
                        )
                    except PlaywrightError as exc:
                        return ActionExecutionResult(
                            ok=False,
                            status="interaction_error",
                            message=str(exc),
                            element_id=elem_id,
                            element_found=True,
                            interactable=False,
                        )

                await page.keyboard.type(text, delay=50)
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Typed text successfully.",
                    element_id=elem_id,
                    element_found=elem_id is not None,
                    interactable=True,
                )

            if action == "press_enter":
                await page.keyboard.press("Enter")
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Pressed Enter.",
                )

            if action == "scroll_down":
                await page.evaluate("window.scrollBy(0, 500)")
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Scrolled down.",
                )

            if action == "scroll_up":
                await page.evaluate("window.scrollBy(0, -500)")
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Scrolled up.",
                )

            if action == "wait":
                await asyncio.sleep(2)
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Waited for content to load.",
                )

            if action == "navigate":
                if not text:
                    return ActionExecutionResult(
                        ok=False,
                        status="invalid_action",
                        message="Navigate actions require a URL in text.",
                    )

                await page.goto(text, timeout=30000)
                await page.wait_for_load_state("domcontentloaded")
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message=f"Navigated to {text}.",
                )

            if action == "back":
                await page.go_back()
                return ActionExecutionResult(
                    ok=True,
                    status="success",
                    message="Navigated back.",
                )

            return ActionExecutionResult(
                ok=False,
                status="invalid_action",
                message=f"Unknown or incomplete action: {action}",
                element_id=elem_id,
            )

        except PlaywrightTimeoutError as exc:
            return ActionExecutionResult(
                ok=False,
                status="timeout",
                message=str(exc),
                element_id=elem_id,
            )
        except PlaywrightError as exc:
            return ActionExecutionResult(
                ok=False,
                status="interaction_error",
                message=str(exc),
                element_id=elem_id,
            )
        except Exception as exc:
            self.logger.error(f"Action execution failed: {exc}")
            return ActionExecutionResult(
                ok=False,
                status="unexpected_error",
                message=str(exc),
                element_id=elem_id,
            )

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough approximation: ~4 chars per token)."""
        return len(text) // 4

    def _build_sliding_history(
        self, window_size: int, max_tokens: int = 100000
    ) -> List[Dict[str, Any]]:
        """
        Build a sliding window of recent history with token limit awareness.
        Older steps are summarized to save context.
        """
        if not self.history:
            return []

        total_tokens = 0
        truncated_history: List[Dict[str, Any]] = []

        for msg in reversed(self.history):
            content = msg.get("content", "")
            if isinstance(content, str):
                msg_tokens = self._estimate_tokens(content)
                if total_tokens + msg_tokens > max_tokens:
                    if truncated_history:
                        summary = {
                            "role": "user",
                            "content": (
                                f"Summary of {len(truncated_history)} previous steps: "
                                + "; ".join(
                                    [str(m.get("content", ""))[:50] for m in truncated_history]
                                )
                            ),
                        }
                        return [summary] + self.history[-(window_size * 2) :]
                    break
                total_tokens += msg_tokens
                truncated_history.insert(0, msg)

        if len(truncated_history) <= window_size * 2:
            return truncated_history

        older_steps = truncated_history[: -window_size * 2]
        summary_parts = []
        for index, msg in enumerate(older_steps):
            if msg["role"] == "assistant":
                content = msg.get("content", "")
                if isinstance(content, str):
                    summary_parts.append(f"[Step {index // 2 + 1}: {content[:100]}]")

        summary = {
            "role": "user",
            "content": f"Previous actions summary: {' '.join(summary_parts)}",
        }

        return [summary] + truncated_history[-window_size * 2 :]

    def _add_step_to_history(
        self,
        thought: str,
        action: str,
        elem_id: Optional[int],
        text: str,
        success: bool,
        result_summary: Optional[str] = None,
    ) -> None:
        """Add a completed step to conversation history."""
        status = "succeeded" if success else "failed"
        content = f"Thought: {thought}\nAction: {action}"
        if elem_id is not None:
            content += f" on element #{elem_id}"
        if text:
            content += f" with text '{text}'"
        content += f"\nResult: Action {status}."
        if result_summary:
            content += f" Details: {result_summary}"

        self.history.append({"role": "assistant", "content": content})

    def _add_error_to_history(self, error_message: str) -> None:
        """Add an error message to history for self-correction."""
        self.history.append(
            {"role": "user", "content": f"System Error: {error_message}"}
        )


def save_task_result(result: TaskResult, log_dir: str) -> str:
    """Save task result to JSON file."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(log_dir, f"run_{result.task_id}_{timestamp}.json")

    result_dict = {
        "task_id": result.task_id,
        "task_instruction": result.task_instruction,
        "task_category": result.task_category,
        "status": result.status,
        "total_cost": result.total_cost,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "error": result.error,
        "console_errors": result.console_errors,
        "steps": [asdict(step) for step in result.steps],
    }

    with open(filepath, "w") as file:
        json.dump(result_dict, file, indent=2)

    return filepath
