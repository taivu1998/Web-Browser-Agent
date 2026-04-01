import argparse
import os
from typing import Any, Dict, List, Optional

import yaml


class ConfigError(Exception):
    """Configuration validation error."""

    pass


REQUIRED_KEYS: Dict[str, List[str]] = {
    "experiment": ["seed", "save_dir"],
    "model": ["name", "max_tokens", "system_prompt"],
    "browser": ["headless", "viewport"],
    "agent": ["max_steps", "history_window", "verification"],
}

OPTIONAL_KEYS_WITH_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "model": {
        "temperature": 0.0,
    },
    "browser": {
        "viewport": {"width": 1280, "height": 720},
        "screenshot": {"max_dimension": 1024, "quality": 70},
    },
    "agent": {
        "verification": {"enabled": True, "pixel_threshold": 0.01},
    },
    "benchmark": {
        "runs_per_task": 3,
    },
}


def _deep_merge_dicts(base: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively fill missing keys from defaults without overwriting explicit values."""
    merged = dict(base)
    for key, default_value in defaults.items():
        current_value = merged.get(key)
        if isinstance(default_value, dict):
            if key not in merged:
                merged[key] = _deep_merge_dicts({}, default_value)
            elif isinstance(current_value, dict):
                merged[key] = _deep_merge_dicts(current_value, default_value)
        elif key not in merged:
            merged[key] = default_value
    return merged


def _validate_number(name: str, value: Any, minimum: Optional[float] = None) -> None:
    """Validate numeric config values and raise a consistent error on failure."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"Invalid value for {name}: expected number, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(
            f"Invalid value for {name}: expected >= {minimum}, got {value!r}"
        )


class ConfigParser:
    """Parses YAML configuration and allows command-line overrides."""

    def __init__(self, config_path: Optional[str] = None, validate: bool = True):
        self.config: Dict[str, Any] = {}
        if config_path:
            self.load_yaml(config_path)
            if validate:
                self.validate()

    def load_yaml(self, path: str) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file {path} not found")
        with open(path, "r") as file:
            self.config = yaml.safe_load(file) or {}
        self._apply_defaults()

    def _apply_defaults(self) -> None:
        """Apply default values for missing optional keys, including nested keys."""
        self.config = _deep_merge_dicts(self.config, OPTIONAL_KEYS_WITH_DEFAULTS)

    def validate(self) -> None:
        """Validate that all required keys are present and values are sensible."""
        missing = []

        for section, keys in REQUIRED_KEYS.items():
            if section not in self.config or not isinstance(self.config[section], dict):
                missing.append(f"Missing section: {section}")
                continue
            for key in keys:
                if key not in self.config[section]:
                    missing.append(f"Missing key: {section}.{key}")

        if missing:
            raise ConfigError("\n".join(missing))

        if not isinstance(self.config["browser"].get("viewport"), dict):
            raise ConfigError(
                "Invalid value for browser.viewport: expected mapping, "
                f"got {self.config['browser'].get('viewport')!r}"
            )
        if not isinstance(self.config["browser"].get("screenshot"), dict):
            raise ConfigError(
                "Invalid value for browser.screenshot: expected mapping, "
                f"got {self.config['browser'].get('screenshot')!r}"
            )
        if not isinstance(self.config["agent"].get("verification"), dict):
            raise ConfigError(
                "Invalid value for agent.verification: expected mapping, "
                f"got {self.config['agent'].get('verification')!r}"
            )

        verification = self.config["agent"]["verification"]
        screenshot = self.config["browser"]["screenshot"]
        viewport = self.config["browser"]["viewport"]

        if not isinstance(self.config["browser"]["headless"], bool):
            raise ConfigError(
                "Invalid value for browser.headless: expected bool, "
                f"got {self.config['browser']['headless']!r}"
            )
        if not isinstance(verification.get("enabled"), bool):
            raise ConfigError(
                "Invalid value for agent.verification.enabled: expected bool, "
                f"got {verification.get('enabled')!r}"
            )
        if not isinstance(self.config["model"]["system_prompt"], str) or not self.config[
            "model"
        ]["system_prompt"].strip():
            raise ConfigError("Invalid value for model.system_prompt: expected non-empty string")
        if not isinstance(self.config["model"]["name"], str) or not self.config["model"][
            "name"
        ].strip():
            raise ConfigError("Invalid value for model.name: expected non-empty string")
        if not isinstance(self.config["experiment"]["save_dir"], str) or not self.config[
            "experiment"
        ]["save_dir"].strip():
            raise ConfigError(
                "Invalid value for experiment.save_dir: expected non-empty string"
            )

        _validate_number("experiment.seed", self.config["experiment"]["seed"])
        _validate_number("model.max_tokens", self.config["model"]["max_tokens"], minimum=1)
        _validate_number(
            "model.temperature", self.config["model"]["temperature"], minimum=0.0
        )
        _validate_number("agent.max_steps", self.config["agent"]["max_steps"], minimum=1)
        _validate_number(
            "agent.history_window", self.config["agent"]["history_window"], minimum=0
        )
        _validate_number(
            "agent.verification.pixel_threshold",
            verification["pixel_threshold"],
            minimum=0.0,
        )
        _validate_number("browser.viewport.width", viewport["width"], minimum=1)
        _validate_number("browser.viewport.height", viewport["height"], minimum=1)
        _validate_number(
            "browser.screenshot.max_dimension", screenshot["max_dimension"], minimum=1
        )
        _validate_number(
            "browser.screenshot.quality", screenshot["quality"], minimum=1
        )
        _validate_number(
            "benchmark.runs_per_task",
            self.config["benchmark"]["runs_per_task"],
            minimum=1,
        )

        if self.config["model"]["temperature"] > 1.0:
            raise ConfigError(
                "Invalid value for model.temperature: expected <= 1.0, "
                f"got {self.config['model']['temperature']!r}"
            )
        if screenshot["quality"] > 100:
            raise ConfigError(
                "Invalid value for browser.screenshot.quality: expected <= 100, "
                f"got {screenshot['quality']!r}"
            )

    def merge_args(self, args: argparse.Namespace) -> None:
        """Merge argparse arguments into the config dictionary."""
        if hasattr(args, "task") and args.task:
            self.config["runtime_task"] = args.task

        if hasattr(args, "url") and args.url:
            self.config["runtime_url"] = args.url

        if hasattr(args, "max_steps") and args.max_steps is not None:
            self.config.setdefault("agent", {})
            self.config["agent"]["max_steps"] = args.max_steps

        if hasattr(args, "headless") and args.headless:
            self.config.setdefault("browser", {})
            self.config["browser"]["headless"] = True

    def __getitem__(self, item: str) -> Any:
        return self.config[item]

    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value with optional default."""
        return self.config.get(key, default)

    def __contains__(self, item: str) -> bool:
        return item in self.config


def parse_args() -> ConfigParser:
    parser = argparse.ArgumentParser(description="Visual Agent SoM Runner")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument("--task", type=str, help="Override task instruction")
    parser.add_argument("--url", type=str, help="Override starting URL")
    parser.add_argument("--max-steps", type=int, help="Override max steps per task")
    parser.add_argument(
        "--headless", action="store_true", help="Force headless browser"
    )
    parser.add_argument(
        "--no-validate", action="store_true", help="Skip config validation"
    )

    args = parser.parse_args()
    config = ConfigParser(args.config, validate=False)
    config.merge_args(args)
    if not args.no_validate:
        config.validate()
    return config
