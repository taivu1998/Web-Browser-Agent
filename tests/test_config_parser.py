import os
import tempfile
import textwrap
import unittest
from argparse import Namespace

from src.config_parser import ConfigError, ConfigParser


class ConfigParserTests(unittest.TestCase):
    def _write_config(self, contents):
        handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        handle.write(textwrap.dedent(contents))
        handle.close()
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def test_partial_nested_defaults_are_merged(self):
        path = self._write_config(
            """
            experiment:
              seed: 1
              save_dir: logs
            model:
              name: claude-test
              max_tokens: 256
              system_prompt: hello
            browser:
              headless: true
              screenshot:
                quality: 55
            agent:
              max_steps: 2
              history_window: 1
              verification:
                enabled: false
            """
        )
        config = ConfigParser(path, validate=True)
        self.assertEqual(config["browser"]["screenshot"]["max_dimension"], 1024)
        self.assertEqual(config["browser"]["screenshot"]["quality"], 55)
        self.assertEqual(config["agent"]["verification"]["enabled"], False)
        self.assertEqual(config["agent"]["verification"]["pixel_threshold"], 0.01)
        self.assertEqual(config["model"]["temperature"], 0.0)

    def test_validation_rejects_invalid_quality(self):
        path = self._write_config(
            """
            experiment:
              seed: 1
              save_dir: logs
            model:
              name: claude-test
              max_tokens: 256
              system_prompt: hello
            browser:
              headless: true
              screenshot:
                quality: 101
            agent:
              max_steps: 2
              history_window: 1
              verification:
                enabled: true
                pixel_threshold: 0.01
            """
        )
        with self.assertRaises(ConfigError):
            ConfigParser(path, validate=True)

    def test_validation_rejects_non_mapping_nested_sections(self):
        path = self._write_config(
            """
            experiment:
              seed: 1
              save_dir: logs
            model:
              name: claude-test
              max_tokens: 256
              system_prompt: hello
            browser:
              headless: true
              screenshot: bad
            agent:
              max_steps: 2
              history_window: 1
              verification: false
            """
        )
        with self.assertRaises(ConfigError):
            ConfigParser(path, validate=True)

    def test_cli_overrides_are_validated_after_merge(self):
        path = self._write_config(
            """
            experiment:
              seed: 1
              save_dir: logs
            model:
              name: claude-test
              max_tokens: 256
              system_prompt: hello
            browser:
              headless: false
            agent:
              max_steps: 2
              history_window: 1
              verification:
                enabled: true
                pixel_threshold: 0.01
            """
        )
        config = ConfigParser(path, validate=False)
        config.merge_args(
            Namespace(task=None, url=None, max_steps=0, headless=True)
        )
        with self.assertRaises(ConfigError):
            config.validate()


if __name__ == "__main__":
    unittest.main()
