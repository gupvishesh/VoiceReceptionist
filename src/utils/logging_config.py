"""
Voice Receptionist — Structured Logging Configuration

Color-coded, component-tagged logging for all modules.
"""

import sys
import logging
from colorama import Fore, Style, init as colorama_init

# Initialize colorama for cross-platform color support
colorama_init(autoreset=True)


# Component color mapping
COMPONENT_COLORS = {
    "STT": Fore.GREEN,
    "BRAIN": Fore.BLUE,
    "ORCHESTRATOR": Fore.CYAN,
    "INTERPRETER": Fore.YELLOW,
    "PLANNER": Fore.MAGENTA,
    "GENERATOR": Fore.RED,
    "TTS": Fore.CYAN,
    "CONFIG": Fore.WHITE,
    "MAIN": Fore.WHITE,
}


class ColoredFormatter(logging.Formatter):
    """Custom formatter with color-coded component tags."""

    LEVEL_COLORS = {
        logging.DEBUG: Fore.WHITE + Style.DIM,
        logging.INFO: Fore.WHITE,
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.RED + Style.BRIGHT,
    }

    def format(self, record: logging.LogRecord) -> str:
        # Extract component from logger name
        component = record.name.upper().split(".")[-1]
        component_color = COMPONENT_COLORS.get(component, Fore.WHITE)
        level_color = self.LEVEL_COLORS.get(record.levelno, Fore.WHITE)

        # Format: [COMPONENT] LEVEL: message
        tag = f"{component_color}[{component}]{Style.RESET_ALL}"
        level = f"{level_color}{record.levelname}{Style.RESET_ALL}"
        message = record.getMessage()

        return f"{tag} {level}: {message}"


def setup_logging(level: str = "INFO") -> None:
    """Set up structured logging with colored output.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
    """
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler with colored formatter
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ColoredFormatter())
    root_logger.addHandler(console_handler)

    # Suppress noisy third-party loggers
    for noisy in ["urllib3", "filelock", "transformers.tokenization", "torch"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
