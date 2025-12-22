import logging
import os
from datetime import datetime
from pathlib import Path

from students_performance.utils.common import read_yaml


def setup_logger(config_path: str = "config/config.yaml"):
    """
    Sets up logging configuration
    """
    config = read_yaml(config_path)

    log_dir = config["logging"]["log_dir"]
    log_file = config["logging"]["log_file"]
    log_level = config["logging"]["log_level"]

    os.makedirs(log_dir, exist_ok=True)

    log_file_path = Path(log_dir) / log_file

    logging.basicConfig(
        filename=log_file_path,
        format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        level=getattr(logging, log_level),
        filemode="a"
    )

    return logging.getLogger()
