"""Utility functions for configuration, logging, and directory management.

Includes:
- TOML configuration loading
- Directory creation
- Logger setup with custom levels
"""

import os
import sys
import tomllib
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from utils.custom_logger import CustomLogger, get_logger


def load_config(path="config.toml"):
    """Load configuration from TOML file."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def create_directory(directories: list):
    """Create directory if it does not exist."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def load_configuration_from_toml_file():
    """Load configuration parameters from TOML file for training, directories and filenames
    creation."""
    config = load_config()
    dataset_path = config.get("paths", {}).get("dataset_path", "")

    epochs = config.get("training", {}).get("epochs", 30)
    dropout = config.get("training", {}).get("dropout", 0.2)
    latent_dim = config.get("training", {}).get("latent_dim", 16)
    hidden_dims = config.get("training", {}).get("hidden_dims", [256, 128])

    logs_dir = config.get("directories", {}).get("logs_dir", "logs")
    plots_dir = config.get("directories", {}).get("plots_dir", "plots")
    shap_dir = config.get("directories", {}).get("shap_dir", "shap")
    html_dir = config.get("directories", {}).get("html_dir", "html")

    log_filename = config.get("filenames", {}).get("log_filename", "log_ml_training")
    training_dir = config.get("directories", {}).get("training_dir", "ml_training_parameters")

    return (
        dataset_path,
        epochs,
        dropout,
        latent_dim,
        hidden_dims,
        logs_dir,
        log_filename,
        training_dir,
        plots_dir,
        shap_dir,
        html_dir,
    )


def setup_log_file(output_dir: str, log_filename: str):
    """Set up logging to both terminal and a log file."""
    log_filename = os.path.join(
        output_dir, f"{log_filename}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    logger = get_logger(name=log_filename, log_file=log_filename)

    return logger, log_filename


def log(message: str, logger: CustomLogger, level="info"):
    """Log a message to both terminal and file."""
    if level.lower() == "info":
        logger.info(message)
    elif level.lower() == "warning":
        logger.warning(message)
    elif level.lower() == "error":
        logger.error(message)
    elif level.lower() == "done":
        logger.done(message)
    else:
        logger.info(message)
