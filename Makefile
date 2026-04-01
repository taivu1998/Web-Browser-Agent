.PHONY: install clean demo benchmark setup venv test lint format typecheck smoke

# Virtual environment directory
VENV = venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

# Create virtual environment
venv:
	python -m venv $(VENV)
	$(PIP) install --upgrade pip

# Full setup: create venv, install deps, install browser
setup: venv
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	$(VENV)/bin/playwright install chromium
	@echo ""
	@echo "Setup complete! Next steps:"
	@echo "1. Copy .env.example to .env: cp .env.example .env"
	@echo "2. Add your Anthropic API key to .env"
	@echo "3. Run 'make demo' to test the agent"

# Legacy install (uses system python)
install:
	pip install -e .
	pip install -r requirements.txt
	playwright install chromium

clean:
	rm -rf logs/*
	rm -rf $(VENV)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -name "*.pyc" -delete

# Day 5 Deliverable: Single Task Inference
demo:
	$(PYTHON) scripts/inference.py --task "Go to Google and search for 'Anthropic Computer Use'"

# Day 4 Deliverable: Evaluation Suite
benchmark:
	$(PYTHON) scripts/evaluate.py --config configs/default.yaml

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m compileall src scripts tests

format:
	@echo "No formatter configured yet. Planned toolchain includes ruff/black."

typecheck:
	@echo "Type checking is not configured yet."

smoke:
	$(PYTHON) -m unittest tests.test_dataset tests.test_evaluate -v

# Run with headless browser (for CI/testing)
demo-headless:
	$(PYTHON) scripts/inference.py --task "Go to Google and search for 'Anthropic'" --headless

# Run a custom task
run:
	@read -p "Enter task: " task; \
	$(PYTHON) scripts/inference.py --task "$$task"

# Run with custom URL
run-url:
	@read -p "Enter task: " task; \
	read -p "Enter URL: " url; \
	$(PYTHON) scripts/inference.py --task "$$task" --url "$$url"
