import argparse
import yaml
import os
from typing import Dict, Any, List, Optional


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


class ConfigParser:
    """Parses YAML configuration and allows command-line overrides."""

    def __init__(self, config_path: Optional[str] = None, validate: bool = True):
        self.config: Dict[str, Any] = {}
        if config_path:
            self.load_yaml(config_path)
            if validate:
                self.validate()

    def load_yaml(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file {path} not found")
        with open(path, "r") as f:
            self.config = yaml.safe_load(f)
        self._apply_defaults()

    def _apply_defaults(self):
        """Apply default values for missing optional keys."""
        for section, defaults in OPTIONAL_KEYS_WITH_DEFAULTS.items():
            if section not in self.config:
                self.config[section] = {}
            for key, default in defaults.items():
                if key not in self.config[section]:
                    self.config[section][key] = default

    def validate(self) -> None:
        """Validate that all required keys are present."""
        missing = []

        for section, keys in REQUIRED_KEYS.items():
            if section not in self.config:
                missing.append(f"Missing section: {section}")
                continue
            for key in keys:
                if key not in self.config[section]:
                    missing.append(f"Missing key: {section}.{key}")

        # Validate nested structures
        if "verification" in self.config.get("agent", {}):
            verif = self.config["agent"]["verification"]
            if "enabled" not in verif:
                missing.append("Missing key: agent.verification.enabled")
            if "pixel_threshold" not in verif:
                missing.append("Missing key: agent.verification.pixel_threshold")

        if missing:
            raise ConfigError("\n".join(missing))

    def merge_args(self, args: argparse.Namespace):
        """Merges argparse arguments into the config dictionary."""
        # Task override
        if hasattr(args, "task") and args.task:
            self.config["runtime_task"] = args.task

        # URL override
        if hasattr(args, "url") and args.url:
            self.config["runtime_url"] = args.url

        # Max steps override
        if hasattr(args, "max_steps") and args.max_steps:
            if "agent" not in self.config:
                self.config["agent"] = {}
            self.config["agent"]["max_steps"] = args.max_steps

        # Headless override
        if hasattr(args, "headless") and args.headless:
            self.config["browser"]["headless"] = True

    def __getitem__(self, item):
        return self.config[item]

    def get(self, key, default=None):
        """Get a config value with optional default."""
        return self.config.get(key, default)

    def __contains__(self, item):
        return item in self.config


def parse_args():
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
    validate = not args.no_validate
    config = ConfigParser(args.config, validate=validate)
    config.merge_args(args)
    return config
