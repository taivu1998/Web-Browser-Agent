import logging
import os
import shutil
import tempfile
import unittest

from src.utils import setup_logger


class UtilsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(self.temp_dir, ignore_errors=True))

    def test_setup_logger_is_idempotent(self):
        logger_name = "test-utils-logger"
        logger = logging.getLogger(logger_name)
        logger.handlers = []

        first = setup_logger(logger_name, self.temp_dir)
        second = setup_logger(logger_name, self.temp_dir)

        self.assertIs(first, second)
        self.assertEqual(len(second.handlers), 2)
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "run.log")))


if __name__ == "__main__":
    unittest.main()
