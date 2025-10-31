"""Custom logger utilities using Python's logging module and Rich for colored output.

Defines a custom DONE logging level between INFO and WARNING, and provides
a helper function `get_logger` to create logger instances with console
and optional file handlers.
"""

import logging

from rich.console import Console
from rich.logging import RichHandler

# Global console for colored terminal printing
console = Console()

# Define a custom DONE level: between INFO(20) and WARNING(30)
DONE_LEVEL_NUM = 25

logging.addLevelName(DONE_LEVEL_NUM, "DONE")


class CustomLogger(logging.Logger):
    """Define a custom logger class that adds a DONE logging level."""

    def done(self, message, *args, **kwargs):
        """Log a message with the custom DONE level."""
        if self.isEnabledFor(DONE_LEVEL_NUM):
            self._log(DONE_LEVEL_NUM, message, args, **kwargs)


logging.setLoggerClass(CustomLogger)


def get_logger(name: str, log_file: str):
    """Get custom logger object."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    handlers = []

    # Rich console handler
    rich_handler = RichHandler(console=console, markup=True)
    handlers.append(rich_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)

        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )

        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    # Avoid duplicate handlers if logger already exists
    if not logger.hasHandlers():
        for h in handlers:
            logger.addHandler(h)

    return logger
