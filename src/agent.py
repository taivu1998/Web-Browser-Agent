import asyncio
import logging
import json
import os
from datetime import datetime
from playwright.async_api import async_playwright
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

from src.model import VLMClient
from src.utils import encode_image, calculate_pixel_diff, save_screenshot
from src.dataset import Task

# Common User-Agent to avoid bot detection
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# JavaScript for Hybrid SoM: Visual Overlay + DOM Tagging
# Improved: covers element bounds, more comprehensive selectors
SOM_JS = """
() => {
    // Clear previous overlays
    document.querySelectorAll('.som-overlay').forEach(e => e.remove());

    // Comprehensive selector for interactive elements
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

    elements.forEach(el => {
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);

        // Filter: visible, non-zero size, in viewport
        if (rect.width > 5 && rect.height > 5 &&
            style.visibility !== 'hidden' &&
            style.display !== 'none' &&
            style.opacity !== '0' &&
            rect.bottom > 0 && rect.top < window.innerHeight &&
            rect.right > 0 && rect.left < window.innerWidth) {

            counter++;

            // 1. Tag DOM for robust grounding
            el.setAttribute('data-agent-id', counter);

            // 2. Visual Overlay for VLM - covers full element bounds
            const div = document.createElement('div');
            div.className = 'som-overlay';
            div.textContent = counter;
            div.style.cssText = `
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

            document.body.appendChild(div);

            // Store element info for debugging
            elementMap.push({
                id: counter,
                tag: el.tagName.toLowerCase(),
                text: (el.textContent || '').trim().slice(0, 50),
                type: el.type || el.getAttribute('role') || ''
            });
        }
    });

    return { count: counter, elements: elementMap };
}
"""


@dataclass
class StepResult:
    """Records details of a single agent step."""

    step: int
    thought: str
    action: str
    target_element_id: Optional[int]
    text: Optional[str]
    outcome: str  # 'success', 'failed', 'hallucination', 'ghost_click'
    url_before: str
    url_after: str
    screenshot_file: Optional[str] = None
    cost: float = 0.0


@dataclass
class TaskResult:
    """Records the complete result of a task run."""

    task_id: str
    task_instruction: str
    status: str  # 'success', 'failed', 'max_steps_reached'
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
        self.history: List[Dict] = []
        self.step_results: List[StepResult] = []

    def _get_screenshot_config(self) -> tuple:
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
            status="in_progress",
            start_time=datetime.now().isoformat(),
        )

        self.history = []
        self.step_results = []
        console_errors = []

        async with async_playwright() as p:
            try:
                browser = await p.chromium.launch(
                    headless=self.config["browser"]["headless"]
                )
            except Exception as e:
                self.logger.error(f"Failed to launch browser: {e}")
                result.status = "failed"
                result.error = f"Browser launch failed: {str(e)}"
                result.end_time = datetime.now().isoformat()
                return result

            try:
                context = await browser.new_context(
                    viewport=self.config["browser"]["viewport"], user_agent=USER_AGENT
                )
                page = await context.new_page()

                def handle_console(msg):
                    if msg.type == "error":
                        console_errors.append(msg.text)
                        self.logger.warning(f"Console error: {msg.text}")

                page.on("console", handle_console)
            except Exception as e:
                self.logger.error(f"Failed to create browser context: {e}")
                result.status = "failed"
                result.error = f"Browser context failed: {str(e)}"
                result.end_time = datetime.now().isoformat()
                await browser.close()
                return result

            # Create logs directory for screenshots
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
            except Exception as e:
                self.logger.error(f"Failed to load initial URL: {e}")
                result.status = "failed"
                result.error = f"Navigation failed: {str(e)}"
                result.end_time = datetime.now().isoformat()
                await browser.close()
                return result

            step = 0
            max_dim, quality = self._get_screenshot_config()

            while step < self.config["agent"]["max_steps"]:
                step += 1
                url_before = page.url

                # 1. Observation (SoM Injection)
                try:
                    som_result = await page.evaluate(SOM_JS)
                    element_count = (
                        som_result.get("count", 0)
                        if isinstance(som_result, dict)
                        else som_result
                    )
                    self.logger.info(
                        f"Step {step}: Found {element_count} interactive elements"
                    )
                except Exception as e:
                    self.logger.warning(f"SoM injection failed: {e}")
                    element_count = 0

                await asyncio.sleep(0.3)  # Render wait

                screenshot = await page.screenshot(format="jpeg", quality=quality)
                screenshot_file = os.path.join(screenshot_dir, f"step_{step:02d}.jpg")
                save_screenshot(screenshot, screenshot_file)

                # 2. Reasoning
                b64_img = encode_image(screenshot, max_dim=max_dim, quality=quality)

                # Build context-aware history (sliding window)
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

                # 3. Check for completion
                if action == "done":
                    step_result.outcome = "success"
                    self.step_results.append(step_result)
                    self.logger.info("Agent signaled task completion.")
                    result.status = "success"
                    break

                # 4. Execution
                action_success = await self._execute_action(page, action, elem_id, text)

                if not action_success:
                    if elem_id:
                        step_result.outcome = "hallucination"
                        self.logger.warning(
                            f"Hallucination: Element ID {elem_id} not found."
                        )
                        self._add_error_to_history(
                            f"Element ID {elem_id} does not exist. Choose a different element."
                        )
                    else:
                        step_result.outcome = "failed"
                    self.step_results.append(step_result)
                    self._add_step_to_history(
                        thought, action, elem_id, text, success=False
                    )
                    continue

                # 5. Verification (The Twist)
                await asyncio.sleep(1.5)  # Network wait

                url_after = page.url
                step_result.url_after = url_after

                if self.config["agent"]["verification"]["enabled"]:
                    new_screenshot = await page.screenshot(
                        format="jpeg", quality=quality
                    )
                    # Save verification screenshot for debugging
                    verify_screenshot_file = os.path.join(
                        screenshot_dir, f"step_{step:02d}_verify.jpg"
                    )
                    save_screenshot(new_screenshot, verify_screenshot_file)

                    pixel_diff = calculate_pixel_diff(screenshot, new_screenshot)
                    url_changed = url_before != url_after

                    threshold = self.config["agent"]["verification"]["pixel_threshold"]

                    if pixel_diff < threshold and not url_changed:
                        step_result.outcome = "ghost_click"
                        self.logger.warning(
                            f"Ghost Click detected (pixel_diff={pixel_diff:.4f}). Screen did not change."
                        )
                        self._add_error_to_history(
                            "Action had no visible effect. The element may be disabled or the click missed. Try a different element or approach."
                        )
                        self.step_results.append(step_result)
                        # Capture fresh screenshot for next iteration to avoid infinite loop
                        await asyncio.sleep(0.5)
                        screenshot = await page.screenshot(
                            format="jpeg", quality=quality
                        )
                        screenshot_file = os.path.join(
                            screenshot_dir, f"step_{step:02d}_ghost.jpg"
                        )
                        save_screenshot(screenshot, screenshot_file)
                        continue
                    else:
                        self.logger.info(
                            f"Verification passed (pixel_diff={pixel_diff:.4f}, url_changed={url_changed})"
                        )

                step_result.outcome = "success"
                self.step_results.append(step_result)
                self._add_step_to_history(thought, action, elem_id, text, success=True)

            # Check if we hit max steps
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

    async def _execute_action(
        self, page, action: str, elem_id: Optional[int], text: str
    ) -> bool:
        """
        Execute the specified action on the page.

        Returns:
            bool: True if action executed successfully
        """
        try:
            if action == "click" and elem_id:
                loc = page.locator(f'[data-agent-id="{elem_id}"]')
                if await loc.count() > 0:
                    await loc.first.click(timeout=5000)
                    return True
                return False

            elif action == "type" and text:
                # First click on the target input field if element_id provided
                if elem_id:
                    loc = page.locator(f'[data-agent-id="{elem_id}"]')
                    if await loc.count() > 0:
                        await loc.first.click(timeout=5000)
                        await asyncio.sleep(0.3)  # Wait for focus
                    else:
                        self.logger.warning(
                            f"Type action: Element ID {elem_id} not found"
                        )
                        return False
                await page.keyboard.type(text, delay=50)
                return True

            elif action == "press_enter":
                await page.keyboard.press("Enter")
                return True

            elif action == "scroll_down":
                await page.evaluate("window.scrollBy(0, 500)")
                return True

            elif action == "scroll_up":
                await page.evaluate("window.scrollBy(0, -500)")
                return True

            elif action == "wait":
                await asyncio.sleep(2)
                return True

            elif action == "navigate" and text:
                await page.goto(text, timeout=30000)
                await page.wait_for_load_state("domcontentloaded")
                return True

            elif action == "back":
                await page.go_back()
                return True

            else:
                self.logger.warning(f"Unknown or incomplete action: {action}")
                return False

        except Exception as e:
            self.logger.error(f"Action execution failed: {e}")
            return False

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough approximation: ~4 chars per token)."""
        return len(text) // 4

    def _build_sliding_history(
        self, window_size: int, max_tokens: int = 100000
    ) -> List[Dict]:
        """
        Build a sliding window of recent history with token limit awareness.
        Older steps are summarized to save context.

        Args:
            window_size: Number of recent conversation turns to keep
            max_tokens: Maximum tokens to use for history
        """
        if not self.history:
            return []

        total_tokens = 0
        truncated_history = []

        for msg in reversed(self.history):
            content = msg.get("content", "")
            if isinstance(content, str):
                msg_tokens = self._estimate_tokens(content)
                if total_tokens + msg_tokens > max_tokens:
                    if truncated_history:
                        summary = {
                            "role": "user",
                            "content": f"Summary of {len(truncated_history)} previous steps: {'; '.join([str(m.get('content', ''))[:50] for m in truncated_history])}",
                        }
                        return [summary] + self.history[-(window_size * 2) :]
                    break
                total_tokens += msg_tokens
                truncated_history.insert(0, msg)

        if len(truncated_history) <= window_size * 2:
            return truncated_history

        older_steps = truncated_history[: -window_size * 2]
        summary_parts = []
        for i, msg in enumerate(older_steps):
            if msg["role"] == "assistant":
                content = msg.get("content", "")
                if isinstance(content, str):
                    summary_parts.append(f"[Step {i // 2 + 1}: {content[:100]}]")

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
    ):
        """Add a completed step to conversation history."""
        status = "succeeded" if success else "failed"
        content = f"Thought: {thought}\nAction: {action}"
        if elem_id:
            content += f" on element #{elem_id}"
        if text:
            content += f" with text '{text}'"
        content += f"\nResult: Action {status}."

        self.history.append({"role": "assistant", "content": content})

    def _add_error_to_history(self, error_message: str):
        """Add an error message to history for self-correction."""
        self.history.append(
            {"role": "user", "content": f"System Error: {error_message}"}
        )


def save_task_result(result: TaskResult, log_dir: str):
    """Save task result to JSON file."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(log_dir, f"run_{result.task_id}_{timestamp}.json")

    # Convert to dict, handling nested dataclasses
    result_dict = {
        "task_id": result.task_id,
        "task_instruction": result.task_instruction,
        "status": result.status,
        "total_cost": result.total_cost,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "error": result.error,
        "console_errors": result.console_errors,
        "steps": [asdict(step) for step in result.steps],
    }

    with open(filepath, "w") as f:
        json.dump(result_dict, f, indent=2)

    return filepath
