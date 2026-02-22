# Visual-Agent-SoM: Autonomous Web Navigation via Set-of-Mark Grounded Vision-Language Models

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Architecture-Agentic_Loop-DC143C?style=for-the-badge" alt="Architecture">
  <img src="https://img.shields.io/badge/VLM-Claude_3.5_Sonnet-7C3AED?style=for-the-badge&logo=anthropic" alt="Claude">
  <img src="https://img.shields.io/badge/Automation-Playwright_(async)-2EAD33?style=for-the-badge&logo=playwright" alt="Playwright">
</p>

<p align="center">
  An autonomous web navigation agent that combines <strong>Vision-Language Model (VLM)</strong> reasoning with a novel <strong>Hybrid Set-of-Mark (SoM)</strong> grounding mechanism and a <strong>Verify-Act-Verify self-correction loop</strong> for robust, closed-loop browser automation. Built on <strong>Claude 3.5 Sonnet</strong> and <strong>async Playwright</strong>.
</p>

---

## Table of Contents

1. [Motivation & Research Context](#motivation--research-context)
2. [Key Contributions](#key-contributions)
3. [System Architecture](#system-architecture)
4. [Technical Deep Dive](#technical-deep-dive)
   - [Hybrid Set-of-Mark (SoM) Grounding](#1-hybrid-set-of-mark-som-grounding)
   - [Verify-Act-Verify Self-Correction Loop](#2-verify-act-verify-self-correction-loop)
   - [Token-Aware Sliding Window Context Management](#3-token-aware-sliding-window-context-management)
   - [Multimodal API Orchestration Layer](#4-multimodal-api-orchestration-layer)
5. [Action Space & Decision Format](#action-space--decision-format)
6. [Quick Start](#quick-start)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Configuration Reference](#configuration-reference)
10. [Evaluation & Benchmarking](#evaluation--benchmarking)
11. [Observability & Logging](#observability--logging)
12. [Error Taxonomy & Recovery Strategies](#error-taxonomy--recovery-strategies)
13. [Related Work](#related-work)
14. [Roadmap](#roadmap)
15. [Citation](#citation)
16. [License](#license)

---

## Motivation & Research Context

Autonomous web navigation is an open challenge at the intersection of embodied AI, multimodal reasoning, and program synthesis. While recent Vision-Language Models (VLMs) demonstrate strong visual understanding, deploying them as closed-loop web agents exposes three fundamental failure modes:

| Failure Mode | Root Cause | Prevalence in Naive Agents |
|:---|:---|:---:|
| **Grounding hallucination** | VLM generates references to non-existent UI elements | ~15-25% of actions |
| **Silent action failure** | Click/type executes but has no DOM effect (disabled elements, overlays, z-index occlusion) | ~10-20% of actions |
| **Context window overflow** | Long-horizon tasks exceed token limits, causing the agent to lose track of prior state | Degrades after 5-8 steps |

Existing approaches such as [WebArena](https://webarena.dev/) (Zhou et al., 2023), [Mind2Web](https://osu-nlp-group.github.io/Mind2Web/) (Deng et al., 2023), and [SeeAct](https://osu-nlp-group.github.io/SeeAct/) (Zheng et al., 2024) primarily address grounding through either HTML-based element descriptions or visual annotations. However, they largely operate in **open-loop** mode: the agent issues an action and assumes it succeeded, with no runtime verification of state change.

**Visual-Agent-SoM** addresses all three failure modes through a unified architecture that combines:

1. A **Hybrid SoM** mechanism that provides dual grounding (visual overlays *and* DOM-level `data-agent-id` attributes) to eliminate hallucination
2. A **Verify-Act-Verify loop** with pixel-level state verification to detect and self-correct silent action failures
3. A **token-aware sliding window** with progressive summarization to maintain coherent context over long-horizon tasks

---

## Key Contributions

### 1. Hybrid Set-of-Mark (SoM) Grounding
Unlike pure visual-only SoM ([Yang et al., 2023](https://arxiv.org/abs/2310.11441)) or DOM-only approaches, this system performs **dual grounding**: numbered visual overlays rendered on screenshots give the VLM explicit element references, while `data-agent-id` DOM attributes provide deterministic Playwright locators. This eliminates the gap between what the model *sees* and what the automation framework *selects*, reducing grounding hallucination to near zero.

### 2. Verify-Act-Verify Self-Correction Loop
After every action execution, the system captures a verification screenshot and computes a **normalized pixel-level difference** against the pre-action state. If the difference falls below a configurable threshold and the URL remains unchanged, the system classifies the action as a **ghost click** and injects an error signal into the conversation history, enabling the VLM to self-correct in the next reasoning step. This closed-loop mechanism is the core differentiator from open-loop agents.

### 3. Token-Aware Sliding Window with Progressive Summarization
The history manager estimates token counts per message (char/4 heuristic) and dynamically constructs a sliding window that summarizes older steps while preserving recent interactions at full fidelity. This allows the agent to maintain coherent reasoning over 15+ step tasks without exceeding the 200K context window.

### 4. Production-Grade Engineering
Async Playwright for non-blocking browser automation, exponential backoff retry with rate limiting, multi-level JSON extraction from VLM outputs, comprehensive cost tracking, User-Agent spoofing, console error capture, and structured JSON result export with per-step screenshots.

---

## System Architecture

```
                              ┌─────────────────────────────────┐
                              │        Visual-Agent-SoM         │
                              └──────────────┬──────────────────┘
                                             │
                    ┌────────────────────────────────────────────────┐
                    │              AgentEngine (Main Loop)           │
                    │    Observe ──▶ Reason ──▶ Act ──▶ Verify      │
                    └───────┬───────────┬────────────┬──────────────┘
                            │           │            │
              ┌─────────────┘           │            └──────────────┐
              ▼                         ▼                           ▼
   ┌─────────────────┐      ┌────────────────────┐     ┌────────────────────┐
   │  Playwright      │      │    VLMClient        │     │   Pixel-Diff       │
   │  (async browser) │      │    (Claude 3.5)     │     │   Verifier         │
   │                  │      │                     │     │                    │
   │  • SoM injection │      │  • Rate limiting    │     │  • Pre/post diff   │
   │  • DOM tagging   │      │  • Retry w/ backoff │     │  • Ghost click     │
   │  • Screenshots   │      │  • Cost tracking    │     │    detection       │
   │  • Action exec   │      │  • JSON extraction  │     │  • URL change      │
   └─────────────────┘      └────────────────────┘     │    monitoring      │
                                                        └────────────────────┘
              │                         │                           │
              └─────────────────────────┼───────────────────────────┘
                                        ▼
                             ┌────────────────────┐
                             │  Sliding Window     │
                             │  History Manager    │
                             │                     │
                             │  • Token estimation │
                             │  • Summarization    │
                             │  • Error injection  │
                             └────────────────────┘
```

### Module Map

| Module | Path | Responsibility |
|:---|:---|:---|
| **AgentEngine** | `src/agent.py` | Core agentic loop: SoM injection, VLM reasoning, action dispatch, pixel-diff verification, history management |
| **VLMClient** | `src/model.py` | Claude API abstraction: multimodal message construction, retry logic with exponential backoff, rate limiting, token cost tracking, robust JSON extraction |
| **ConfigParser** | `src/config_parser.py` | YAML config loading with schema validation, default injection, CLI argument merging |
| **TaskDataset** | `src/dataset.py` | Task definitions following the Mind2Web taxonomy (Retrieval, Navigation, Form) |
| **Utilities** | `src/utils.py` | Image processing (resize, compress, base64 encode), pixel-diff computation, seeding for reproducibility, structured logging |
| **Inference** | `scripts/inference.py` | Single-task runner with Rich terminal UI |
| **Evaluate** | `scripts/evaluate.py` | Multi-task benchmark suite with aggregate metrics, per-task breakdown, and JSON export |

---

## Technical Deep Dive

### 1. Hybrid Set-of-Mark (SoM) Grounding

The SoM mechanism injects JavaScript into the live page to simultaneously create visual annotations and DOM-level metadata. This dual-channel approach ensures that the VLM's visual references map deterministically to actionable Playwright locators.

**Element Detection Pipeline:**

```
DOM Query (16 selector types)
    │
    ├── button, a, input, textarea, select
    ├── [role="button|link|textbox|menuitem|tab|checkbox|radio|combobox"]
    ├── [onclick], [tabindex]:not([tabindex="-1"])
    └── label[for], summary
    │
    ▼
Visibility Filter
    │
    ├── Bounding box: width > 5px AND height > 5px
    ├── Computed style: visibility !== 'hidden', display !== 'none', opacity !== '0'
    └── Viewport intersection: bottom > 0, top < innerHeight, right > 0, left < innerWidth
    │
    ▼
Dual Tagging
    │
    ├── DOM:    el.setAttribute('data-agent-id', counter)
    └── Visual: Overlay div with red border, yellow background,
                numbered label at z-index 2147483647 (max)
```

**Why dual grounding matters:** Pure visual SoM relies on the VLM to correctly OCR the overlay number and the automation framework to re-locate the element via coordinates — a brittle pipeline. By embedding `data-agent-id` directly in the DOM, the agent queries `page.locator('[data-agent-id="N"]')` for exact element resolution, eliminating coordinate drift and rendering ambiguity.

### 2. Verify-Act-Verify Self-Correction Loop

The core innovation is a closed-loop verification mechanism that detects action failures without requiring external reward signals.

```
Step t:
    ┌──────────────────────────────────────────────────────┐
    │ 1. OBSERVE   │ Inject SoM → capture screenshot_t    │
    │ 2. REASON    │ VLM(history, screenshot_t, task)      │
    │              │ → {thought, action, element_id, text} │
    │ 3. ACT       │ Execute via Playwright                │
    │ 4. VERIFY    │ Wait 1.5s → capture screenshot_t+1    │
    │              │                                        │
    │              │ pixel_diff = mean(|s_t - s_{t+1}|)/255│
    │              │ url_changed = url_t ≠ url_{t+1}       │
    │              │                                        │
    │              │ if pixel_diff < τ AND ¬url_changed:   │
    │              │   → GHOST CLICK detected               │
    │              │   → Inject error into history          │
    │              │   → Agent self-corrects at step t+1    │
    │              │ else:                                   │
    │              │   → Action verified successful         │
    └──────────────────────────────────────────────────────┘
```

**Pixel-diff computation** (`src/utils.py`): Both screenshots are downscaled to 256x256 grayscale, converted to float32 arrays, and compared element-wise. The mean absolute difference normalized by 255 yields a [0, 1] scalar. The default threshold `τ = 0.01` catches stale-screen scenarios while tolerating minor rendering jitter (cursor blink, animation frames).

**Self-correction mechanism:** When a ghost click is detected, the system appends to the conversation history:
```
System Error: Action had no visible effect. The element may be disabled
or the click missed. Try a different element or approach.
```
This error signal provides the VLM with explicit negative feedback, enabling it to reason about alternative strategies in the next step — a form of in-context learning from failure.

### 3. Token-Aware Sliding Window Context Management

Long-horizon tasks (10+ steps) can easily exhaust context windows when each step includes a screenshot description, action rationale, and outcome. The history manager (`_build_sliding_history`) addresses this:

```
Full history: [msg_1, msg_2, ..., msg_N]

1. Iterate backwards from msg_N, summing estimated tokens (len/4)
2. Stop when cumulative tokens would exceed 100K budget
3. If history exceeds 2 × window_size messages:
   ├── Summarize older steps: "[Step k: <truncated_thought>]"
   └── Keep recent 2 × window_size messages at full fidelity
4. Return: [summary_message] + [recent_messages]
```

This ensures the agent retains full detail for recent decisions while preserving a compressed record of earlier steps, preventing both token overflow and complete amnesia of prior context.

### 4. Multimodal API Orchestration Layer

The `VLMClient` handles the complexity of reliable VLM interaction:

- **Rate limiting:** Token-bucket style limiter at 5 req/s with sleep-based throttling
- **Retry with exponential backoff:** 3 attempts with delays of 2s → 4s → 8s for `RateLimitError`, `APIConnectionError`, and 5xx `APIStatusError`
- **Robust JSON extraction:** 4-level fallback parser handles raw JSON, ` ```json ``` ` blocks, generic ` ``` ``` ` blocks, and substring `{...}` extraction
- **Cost tracking:** Per-request and cumulative token accounting using Claude's published pricing ($3.00/M input, $15.00/M output for Claude 3.5 Sonnet)

---

## Action Space & Decision Format

The agent operates over a discrete action space designed to cover common web interaction patterns:

| Action | Parameters | Semantics |
|:---|:---|:---|
| `click` | `element_id` (required) | Click the SoM-tagged element |
| `type` | `element_id` (optional), `text` (required) | Focus element, then type with 50ms keystroke delay |
| `press_enter` | — | Submit form / trigger search |
| `scroll_down` | — | `window.scrollBy(0, 500)` |
| `scroll_up` | — | `window.scrollBy(0, -500)` |
| `wait` | — | Pause 2s for async content loading |
| `navigate` | `text` (URL) | Direct navigation via `page.goto()` |
| `back` | — | Browser history back |
| `done` | — | Signal task completion (terminates loop) |

**VLM Decision Format (structured JSON):**

```json
{
  "thought": "The search box is element #3. I need to type the query.",
  "action": "type",
  "element_id": 3,
  "text": "Claude AI"
}
```

The `thought` field enables chain-of-thought reasoning before action selection, while the structured output format provides deterministic parsing for the action executor.

---

## Quick Start

```bash
# Clone and setup
git clone <repo-url> && cd Web-Browser-Agent
make setup

# Configure API key
cp .env.example .env
# Edit .env → ANTHROPIC_API_KEY=sk-ant-...

# Run a demo task
make demo
```

---

## Installation

### Automated Setup (Recommended)

```bash
make setup
```

This creates a virtual environment, installs all dependencies, and provisions the Chromium browser via Playwright.

### Manual Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -e . && pip install -r requirements.txt
playwright install chromium
```

### Environment Variables

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-your-api-key-here   # Required
```

---

## Usage

### CLI Interface

```bash
# Basic task (defaults to https://www.google.com)
python scripts/inference.py --task "Search for 'autonomous web agents'"

# Custom starting URL
python scripts/inference.py --task "Find flights SFO to JFK" --url "https://www.kayak.com"

# Override step budget
python scripts/inference.py --task "Complex multi-page task" --max-steps 30

# Headless mode (CI/testing)
python scripts/inference.py --task "Search Google" --headless

# Custom config
python scripts/inference.py --task "Task" --config configs/custom.yaml
```

### Programmatic API

```python
import asyncio
from src.agent import AgentEngine
from src.config_parser import ConfigParser
from src.dataset import Task
from src.utils import setup_logger

async def main():
    config = ConfigParser("configs/default.yaml")
    logger = setup_logger("Agent")

    task = Task(
        id="custom_task",
        category="navigation",
        instruction="Go to Reddit and search for 'LocalLLaMA', sort by Top",
        url="https://www.reddit.com"
    )

    engine = AgentEngine(config, logger)
    result = await engine.run(task)

    print(f"Status: {result.status}")              # success | failed | max_steps_reached
    print(f"Steps taken: {len(result.steps)}")
    print(f"API cost: ${result.total_cost:.4f}")
    print(f"Ghost clicks: {sum(1 for s in result.steps if s.outcome == 'ghost_click')}")

asyncio.run(main())
```

### Makefile Targets

```bash
make setup          # Full environment setup
make demo           # Run demo task (Google search)
make demo-headless  # Headless mode (CI-friendly)
make benchmark      # Run full evaluation suite
make run            # Interactive task prompt
make run-url        # Interactive task + custom URL
make clean          # Remove logs, venv, __pycache__
```

---

## Configuration Reference

All configuration is centralized in `configs/default.yaml` with full CLI override support.

| Parameter | Type | Default | Description |
|:---|:---:|:---:|:---|
| `experiment.seed` | `int` | `42` | Global random seed (Python, NumPy, PyTorch) |
| `experiment.save_dir` | `str` | `"logs"` | Output directory for screenshots and results |
| `model.name` | `str` | `claude-3-5-sonnet-20241022` | Anthropic model identifier |
| `model.max_tokens` | `int` | `1024` | Max output tokens per VLM call |
| `model.temperature` | `float` | `0.0` | Sampling temperature (0 = deterministic greedy) |
| `browser.headless` | `bool` | `false` | Run Chromium in headless mode |
| `browser.viewport` | `dict` | `{width: 1280, height: 720}` | Browser viewport dimensions |
| `browser.screenshot.max_dimension` | `int` | `1024` | Resize longest edge before base64 encoding |
| `browser.screenshot.quality` | `int` | `70` | JPEG compression quality (0-100) |
| `agent.max_steps` | `int` | `15` | Maximum steps before forced termination |
| `agent.history_window` | `int` | `3` | Number of recent conversation turns at full fidelity |
| `agent.verification.enabled` | `bool` | `true` | Enable pixel-diff verification |
| `agent.verification.pixel_threshold` | `float` | `0.01` | Minimum pixel change to confirm action success |
| `benchmark.runs_per_task` | `int` | `3` | Repetitions per task for statistical significance |

**Configuration precedence:** CLI arguments > YAML config > built-in defaults.

---

## Evaluation & Benchmarking

### Benchmark Tasks

The evaluation suite includes tasks spanning the [Mind2Web](https://osu-nlp-group.github.io/Mind2Web/) taxonomy:

| Task ID | Category | Instruction | Target Site |
|:---:|:---|:---|:---|
| `t1` | Retrieval | Find cheapest flight SFO → JFK | kayak.com |
| `t2` | Navigation | Search "LocalLLaMA", sort by Top | reddit.com |
| `t3` | Form Filling | Fill contact form with dummy data | globalsqa.com |

### Running the Benchmark

```bash
make benchmark    # Runs all tasks × runs_per_task (default: 3 × 3 = 9 executions)
```

### Metrics

The evaluation framework computes both task-level and step-level metrics:

| Metric | Description |
|:---|:---|
| `success_rate` | Fraction of tasks completed (agent signaled `done`) |
| `step_success_rate` | Fraction of individual actions verified as effective |
| `hallucination_count` | Actions referencing non-existent element IDs |
| `ghost_click_count` | Actions that executed but produced no state change |
| `total_cost_usd` | Aggregate API spend across all runs |

### Sample Benchmark Output

```json
{
  "timestamp": "2024-01-15T10:30:00",
  "config": {
    "runs_per_task": 3,
    "max_steps": 15,
    "model": "claude-3-5-sonnet-20241022"
  },
  "metrics": {
    "total_runs": 9,
    "success_rate": 0.67,
    "step_success_rate": 0.85,
    "hallucination_count": 3,
    "ghost_click_count": 1,
    "total_cost_usd": 2.45
  }
}
```

---

## Observability & Logging

Every task execution produces a structured artifact bundle:

```
logs/
├── screenshots_{task_id}_{timestamp}/
│   ├── step_01.jpg              # Pre-action screenshot with SoM overlays
│   ├── step_01_verify.jpg       # Post-action verification screenshot
│   ├── step_01_ghost.jpg        # Captured on ghost click detection
│   ├── step_02.jpg
│   └── ...
├── run_{task_id}_{timestamp}.json   # Full execution trace (per-step JSON)
├── benchmark_summary_{timestamp}.json
└── run.log                          # Structured log file
```

**Task result schema:**

```json
{
  "task_id": "demo",
  "task_instruction": "Search for 'Claude AI' on Google",
  "status": "success",
  "total_cost": 0.0157,
  "start_time": "2024-01-15T10:30:00.000000",
  "end_time": "2024-01-15T10:30:18.000000",
  "console_errors": [],
  "steps": [
    {
      "step": 1,
      "thought": "I see the Google homepage. Element #3 is the search input.",
      "action": "type",
      "target_element_id": 3,
      "text": "Claude AI",
      "outcome": "success",
      "url_before": "https://www.google.com",
      "url_after": "https://www.google.com",
      "screenshot_file": "logs/screenshots_demo/step_01.jpg",
      "cost": 0.0052
    }
  ]
}
```

**Step outcome classification:**

| Outcome | Description |
|:---|:---|
| `success` | Action executed and verified via pixel diff |
| `failed` | Action execution raised an exception |
| `hallucination` | Referenced `element_id` does not exist in DOM |
| `ghost_click` | Action executed but pixel diff < threshold |
| `pending` | Action executed, verification not yet performed |

---

## Error Taxonomy & Recovery Strategies

| Failure Mode | Detection Mechanism | Recovery Strategy |
|:---|:---|:---|
| **Grounding hallucination** | `page.locator('[data-agent-id=N]').count() == 0` | Inject error into history; VLM selects different element |
| **Ghost click** | `pixel_diff < τ ∧ ¬url_changed` | Inject error into history; VLM tries alternative approach |
| **API rate limit** | `anthropic.RateLimitError` | Exponential backoff: 2^attempt seconds (max 3 retries) |
| **API connection failure** | `anthropic.APIConnectionError` | Exponential backoff with retry |
| **Server error (5xx)** | `anthropic.APIStatusError` | Exponential backoff with retry |
| **Malformed VLM output** | `json.JSONDecodeError` | 4-level fallback JSON parser; defaults to `wait` action |
| **Navigation timeout** | Playwright `TimeoutError` (30s) | Task marked as failed |
| **Max steps exhausted** | `step >= max_steps` | Task marked as `max_steps_reached` |

---

## Related Work

This project builds on and extends ideas from several lines of research in autonomous web agents and VLM grounding:

- **Set-of-Mark Prompting** ([Yang et al., 2023](https://arxiv.org/abs/2310.11441)) — Introduced visual marks on images to improve VLM spatial reasoning. Visual-Agent-SoM extends this with dual DOM+visual grounding for deterministic element selection.
- **WebArena** ([Zhou et al., 2023](https://arxiv.org/abs/2307.13854)) — Realistic web benchmark for autonomous agents. Our evaluation framework follows a similar task taxonomy.
- **Mind2Web** ([Deng et al., 2023](https://arxiv.org/abs/2306.06070)) — Large-scale dataset for generalist web agents across 137 websites. Our task categories follow Mind2Web's taxonomy (Retrieval, Navigation, Form).
- **SeeAct** ([Zheng et al., 2024](https://arxiv.org/abs/2401.01614)) — Generalist web agent using GPT-4V with grounded action generation. Visual-Agent-SoM differs by adding closed-loop verification.
- **Reflexion** ([Shinn et al., 2023](https://arxiv.org/abs/2303.11366)) — Self-reflection via verbal feedback. Our ghost click detection can be viewed as an automated, pixel-level reflexion mechanism that does not require external reward signals.

---

## Roadmap

- [ ] Multi-tab browser session support
- [ ] Session persistence (cookies, localStorage)
- [ ] Proxy rotation and advanced anti-bot mitigation
- [ ] CAPTCHA detection and human-in-the-loop handoff
- [ ] Multi-VLM backend support (GPT-4V, Gemini Pro Vision)
- [ ] Mind2Web and WebArena benchmark integration
- [ ] Trajectory replay and learning from failure logs
- [ ] Local VLM fallback (LLaVA, CogAgent) for cost reduction

---

## Citation

```bibtex
@software{visual-agent-som-2024,
  title     = {Visual-Agent-SoM: Autonomous Web Navigation via
               Set-of-Mark Grounded Vision-Language Models},
  author    = {Vu, Duc Tai},
  year      = {2024},
  url       = {https://github.com/your-repo/Visual-Agent-SoM},
  note      = {Verify-Act-Verify self-correction loop for closed-loop
               web automation with VLMs}
}
```

---

## License

MIT License — See [LICENSE](LICENSE) for details.
