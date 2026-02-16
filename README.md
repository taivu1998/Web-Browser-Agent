# Visual-Agent-SoM: Autonomous Web Navigation Agent

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Architecture-System_II-red?style=for-the-badge" alt="Architecture">
  <img src="https://img.shields.io/badge/LLM-Claude_3.5_Sonnet-purple?style=for-the-badge&logo=anthropic" alt="Claude">
  <img src="https://img.shields.io/badge/Browser-Playwright-green?style=for-the-badge&logo=playwright" alt="Playwright">
</p>

<p align="center">
  <strong>State-of-the-art autonomous web agent</strong> leveraging <strong>Vision-Language Models (VLMs)</strong> with <strong>Set-of-Mark (SoM)</strong> prompting for robust, grounded web navigation.
</p>

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Architecture](#architecture)
4. [Quick Start](#quick-start)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Configuration](#configuration)
8. [Evaluation](#evaluation)
9. [Technical Deep Dive](#technical-deep-dive)
10. [Action Space](#action-space)
11. [Output Format](#output-format)
12. [Contributing](#contributing)
13. [License](#license)

---

## Overview

Visual-Agent-SoM is an autonomous web navigation agent that combines the power of **Claude 3.5 Sonnet** with innovative **Set-of-Mark (SoM)** prompting to achieve robust, grounded browser automation.

### Why Visual-Agent-SoM?

Traditional LLM-based web agents suffer from:

| Problem | Visual-Agent-SoM Solution |
|---------|------------------------|
| **Grounding hallucinations** | SoM provides explicit element IDs overlaid on screenshots |
| **State management** | Verify-Act-Verify loop detects failed actions |
| **Bot detection** | User-Agent spoofing + human-like delays |
| **API reliability** | Exponential backoff retry logic |
| **Context overflow** | Token-aware sliding window history |

---

## Key Features

### 🔬 Hybrid Set-of-Mark (SoM) Prompting
- **Visual overlays**: Numbered red tags on interactive elements
- **DOM tagging**: `data-agent-id` attributes for robust element selection
- **Comprehensive selectors**: Buttons, links, inputs, roles, and more

### 🛡️ Verify-Act-Verify Loop
- **Pixel-difference verification**: Detects "ghost clicks" that have no effect
- **URL change detection**: Confirms navigation success
- **Self-correction**: Agent learns from failed actions via error history

### ⚡ Production-Ready
- **Async Playwright**: High-performance browser automation
- **Rate limiting**: Configurable API throttling (default: 5 req/sec)
- **Retry logic**: Exponential backoff for transient failures
- **Config validation**: Runtime checking of required parameters

### 📊 Comprehensive Logging
- Step-by-step screenshots (`step_XX.jpg`, `step_XX_verify.jpg`)
- Console error capture for debugging
- JSON result export with full execution trace

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Visual-Agent-SoM                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐    ┌─────────────┐    ┌────────────────────┐   │
│   │  Task    │───▶│  AgentLoop  │───▶│  Verify-Act-Verify │   │
│   │  Input   │    │             │    │      Loop          │   │
│   └──────────┘    └─────────────┘    └────────────────────┘   │
│                           │                      │              │
│                           ▼                      ▼              │
│                    ┌─────────────┐    ┌────────────────────┐   │
│                    │   VLMClient │    │   Screenshot      │   │
│                    │   (Claude)  │    │   Verification    │   │
│                    └─────────────┘    └────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Core Components

| Component | File | Description |
|-----------|------|-------------|
| `AgentEngine` | `src/agent.py` | Main agent loop with Verify-Act-Verify |
| `VLMClient` | `src/model.py` | Claude API wrapper with retry/rate limiting |
| `TaskDataset` | `src/dataset.py` | Task definitions and data loading |
| `ConfigParser` | `src/config_parser.py` | YAML config + CLI argument handling |

---

## Quick Start

### Prerequisites

- Python 3.10+
- Anthropic API Key
- Chromium browser (installed via Playwright)

### 5-Minute Setup

```bash
# 1. Clone and setup
git clone <repo-url>
cd Web-Browser-Agent
make setup

# 2. Configure API key
cp .env.example .env
# Edit .env and add: ANTHROPIC_API_KEY=sk-ant-...

# 3. Run a demo task
make demo
```

### Run Your First Task

```bash
# Basic task (starts at Google)
python scripts/inference.py --task "Search for 'Claude AI' on Google"

# Custom URL
python scripts/inference.py \
  --task "Search for 'LocalLLaMA' and sort by Top" \
  --url "https://www.reddit.com"

# Headless mode (for CI/testing)
python scripts/inference.py --task "Find flights on Kayak" --url "https://www.kayak.com" --headless
```

---

## Installation

### Option 1: Automated Setup (Recommended)

```bash
make setup
```

This will:
1. Create Python virtual environment
2. Install dependencies
3. Install Chromium browser
4. Create `.env` template

### Option 2: Manual Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -e .
pip install -r requirements.txt

# Install browser
playwright install chromium
```

### Environment Variables

Create a `.env` file:

```bash
# Required
ANTHROPIC_API_KEY=sk-ant-your-api-key-here

# Optional (defaults shown)
BROWSER_HEADLESS=false
LOG_LEVEL=INFO
```

---

## Usage

### Command-Line Interface

```bash
# Single task inference
python scripts/inference.py --task "Your task here"

# With custom starting URL
python scripts/inference.py --task "Search Reddit" --url "https://www.reddit.com"

# Override max steps
python scripts/inference.py --task "Complex task" --max-steps 30

# Headless mode
python scripts/inference.py --task "Task" --headless

# Skip config validation
python scripts/inference.py --task "Task" --no-validate
```

### Programmatic Usage

```python
import asyncio
from src.agent import AgentEngine
from src.config_parser import ConfigParser
from src.dataset import Task
from src.utils import setup_logger

async def main():
    config = ConfigParser('configs/default.yaml')
    logger = setup_logger("Agent")
    
    task = Task(
        id="demo",
        category="navigation",
        instruction="Go to Google and search for 'AI'",
        url="https://www.google.com"
    )
    
    engine = AgentEngine(config, logger)
    result = await engine.run(task)
    
    print(f"Status: {result.status}")
    print(f"Steps: {len(result.steps)}")
    print(f"Cost: ${result.total_cost:.4f}")

asyncio.run(main())
```

---

## Configuration

### Default Configuration (`configs/default.yaml`)

```yaml
experiment:
  seed: 42
  save_dir: "logs"

model:
  provider: "anthropic"
  name: "claude-3-5-sonnet-20241022"  # Claude 3.5 Sonnet
  max_tokens: 1024
  system_prompt: |
    You are a precise web navigation agent...

browser:
  headless: false
  viewport: {width: 1280, height: 720}
  screenshot:
    max_dimension: 1024  # Resize for API efficiency
    quality: 70         # JPEG quality (balance of quality/size)

agent:
  max_steps: 15
  history_window: 3      # Recent conversation turns in context

  # Verify-Act-Verify Loop
  verification:
    enabled: true
    pixel_threshold: 0.01  # Minimum pixel change for success

benchmark:
  runs_per_task: 3        # Statistical significance
```

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model.name` | string | `claude-3-5-sonnet-20241022` | Claude model to use |
| `model.max_tokens` | int | 1024 | Max tokens in response |
| `browser.headless` | bool | false | Run browser in headless mode |
| `browser.viewport` | dict | 1280x720 | Browser viewport size |
| `browser.screenshot.max_dimension` | int | 1024 | Resize longest edge |
| `browser.screenshot.quality` | int | 70 | JPEG quality (0-100) |
| `agent.max_steps` | int | 15 | Max steps per task |
| `agent.history_window` | int | 3 | Conversation turns in context |
| `agent.verification.enabled` | bool | true | Enable pixel verification |
| `agent.verification.pixel_threshold` | float | 0.01 | Min pixel change (0-1) |

---

## Evaluation

### Run Benchmark Suite

```bash
make benchmark
```

This runs all tasks in `TaskDataset` with configurable `runs_per_task`.

### Benchmark Output

```json
{
  "timestamp": "2024-01-15T10:30:00",
  "metrics": {
    "total_runs": 9,
    "success_rate": 0.67,
    "successful": 6,
    "failed": 2,
    "max_steps_reached": 1,
    "step_success_rate": 0.85,
    "hallucination_count": 3,
    "ghost_click_count": 1,
    "total_cost_usd": 2.45
  }
}
```

### Metrics Explained

| Metric | Description |
|--------|-------------|
| `success_rate` | Tasks completed successfully |
| `step_success_rate` | Individual actions that succeeded |
| `hallucination_count` | Element IDs that don't exist |
| `ghost_click_count` | Clicks with no visible effect |

---

## Technical Deep Dive

### Set-of-Mark (SoM) Implementation

```javascript
// Hybrid approach: Visual overlay + DOM tagging
const SOM_JS = `
() => {
  // 1. Clear previous overlays
  document.querySelectorAll('.som-overlay').forEach(e => e.remove());

  // 2. Find interactive elements
  const selectors = ['button', 'a', 'input', '[role="button"]', ...];
  const elements = document.querySelectorAll(selectors.join(', '));

  // 3. Tag each element
  elements.forEach(el => {
    if (isVisible(el)) {
      counter++;
      el.setAttribute('data-agent-id', counter);  // DOM tag

      // Visual overlay (z-index: 2147483647)
      const div = createOverlay(counter, rect);
      document.body.appendChild(div);
    }
  });
}
`;
```

### Verify-Act-Verify Loop

```python
# Pseudocode
for step in range(max_steps):
    # 1. Observe: Capture screenshot with SoM
    screenshot = await page.screenshot()
    b64_img = encode_image(screenshot)

    # 2. Reason: Get action from VLM
    decision = await vlm.predict(history, b64_img, task)

    # 3. Act: Execute action
    await execute_action(decision)

    # 4. Verify: Check if action had effect
    new_screenshot = await page.screenshot()
    pixel_diff = calculate_pixel_diff(screenshot, new_screenshot)

    if pixel_diff < threshold:
        # Ghost click detected - retry with different approach
        add_error_to_history("Action had no visible effect")
        continue

    # Success - continue to next step
    add_step_to_history(decision, success=True)
```

### Token Management

```python
# Sliding window with token budget
def _build_sliding_history(window_size, max_tokens=100000):
    total_tokens = 0
    truncated = []

    # Iterate backwards, adding messages until token limit
    for msg in reversed(history):
        msg_tokens = estimate_tokens(msg)
        if total_tokens + msg_tokens > max_tokens:
            break
        truncated.insert(0, msg)

    # Apply sliding window
    return summarize_older(truncated[:-window_size*2]) + truncated[-window_size*2:]
```

---

## Action Space

| Action | Parameters | Description |
|--------|------------|-------------|
| `click` | `element_id` (required) | Click on numbered element |
| `type` | `element_id`, `text` | Click input, then type text |
| `press_enter` | - | Press Enter key |
| `scroll_down` | - | Scroll down 500px |
| `scroll_up` | - | Scroll up 500px |
| `wait` | - | Wait 2 seconds |
| `navigate` | `text` (URL) | Navigate to URL |
| `back` | - | Go back in history |
| `done` | - | Task completed |

### Example VLM Response

```json
{
  "thought": "I need to click on the search input field to enter my search query",
  "action": "type",
  "element_id": 3,
  "text": "Claude AI"
}
```

---

## Output Format

### Task Result JSON

```json
{
  "task_id": "demo",
  "task_instruction": "Search for 'AI' on Google",
  "status": "success",
  "total_cost": 0.15,
  "start_time": "2024-01-15T10:30:00.000000",
  "end_time": "2024-01-15T10:30:45.000000",
  "error": null,
  "console_errors": [],
  "steps": [
    {
      "step": 1,
      "thought": "I see the Google homepage with a search box",
      "action": "type",
      "target_element_id": 1,
      "text": "Claude AI",
      "outcome": "success",
      "url_before": "https://www.google.com",
      "url_after": "https://www.google.com",
      "screenshot_file": "logs/screenshots_demo/step_01.jpg",
      "cost": 0.05
    },
    {
      "step": 2,
      "thought": "Now I need to press Enter to search",
      "action": "press_enter",
      "target_element_id": null,
      "text": "",
      "outcome": "success",
      "url_before": "https://www.google.com",
      "url_after": "https://www.google.com/search?q=Claude+AI",
      "screenshot_file": "logs/screenshots_demo/step_02.jpg",
      "cost": 0.05
    },
    {
      "step": 3,
      "thought": "The search results are displayed, task complete",
      "action": "done",
      "target_element_id": null,
      "text": "",
      "outcome": "success",
      "url_before": "https://www.google.com/search?q=Claude+AI",
      "url_after": "https://www.google.com/search?q=Claude+AI",
      "screenshot_file": "logs/screenshots_demo/step_03.jpg",
      "cost": 0.05
    }
  ]
}
```

### Step Outcome Types

| Outcome | Description |
|---------|-------------|
| `success` | Action executed successfully |
| `pending` | Action executed, verification pending |
| `failed` | Action execution failed |
| `hallucination` | Element ID doesn't exist |
| `ghost_click` | Action had no visible effect |

---

## Makefile Commands

```bash
make setup        # Full setup: venv + deps + browser
make install      # Legacy system-wide install
make demo         # Run demo task
make benchmark    # Run evaluation suite
make demo-headless # Run demo in headless mode
make run          # Interactive task prompt
make run-url      # Interactive task + URL
make clean        # Clean logs and venv
```

---

## Troubleshooting

### Common Issues

**API Key Error**
```
AuthenticationError: Invalid API key
```
→ Check `ANTHROPIC_API_KEY` in `.env`

**Browser Not Installed**
```
Error: Executable doesn't exist
```
→ Run `playwright install chromium`

**Timeout Errors**
```
TimeoutError: Navigation timeout
```
→ Increase `timeout` in config or check network connection

**Rate Limiting**
```
RateLimitError: Too many requests
```
→ Reduce `requests_per_second` in `src/model.py` or use `--headless`

---

## Future Enhancements

- [ ] Multi-tab support
- [ ] Session/cookie persistence
- [ ] Proxy rotation for bot detection
- [ ] CAPTCHA detection and handling
- [ ] Vision-LLM model switching (GPT-4V, etc.)
- [ ] Mind2Web dataset integration
- [ ] Learning from failed trajectories

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

## Citation

```bibtex
@misc{visual-agent-som,
  title = {Visual-Agent-SoM: Robust Web Navigation with VLMs},
  author = {Research Team},
  year = {2024},
  url = {https://github.com/your-repo}
}
```

---

<p align="center">
  <strong>⭐ Star us on GitHub if you find this useful! ⭐</strong>
</p>
