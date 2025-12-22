import os
import zipfile
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

from students_performance.utils.common import read_yaml
from students_performance.utils.logger import setup_logger
from students_performance.exception import CustomException


logger = setup_logger()


class DataIngestion:
    def __init__(self, config_path: str = "config/config.yaml"):
        try:
            self.config = read_yaml(config_path)

            self.dataset = self.config["data_ingestion"]["dataset"]
            self.raw_data_dir = Path(self.config["data_ingestion"]["raw_data_dir"])
            self.filename = self.config["data_ingestion"]["filename"]

            self.raw_data_dir.mkdir(parents=True, exist_ok=True)

        except Exception as e:
            raise CustomException(e)

    def download_data(self):
        """
        Downloads dataset from Kaggle
        """
        try:
            logger.info("Starting data ingestion process")

            api = KaggleApi()
            api.authenticate()

            logger.info(f"Downloading dataset: {self.dataset}")

            api.dataset_download_files(
                self.dataset,
                path=self.raw_data_dir,
                unzip=True
            )

            logger.info("Dataset downloaded and extracted successfully")

        except Exception as e:
            logger.error("Error occurred during data ingestion")
            raise CustomException(e)

    def get_data_path(self) -> Path:
        """
        Returns path of ingested CSV file
        """
        try:
            for file in self.raw_data_dir.iterdir():
                if file.suffix == ".csv":
                    logger.info(f"CSV file found: {file.name}")
                    return file

            raise FileNotFoundError("No CSV file found in raw data directory")

        except Exception as e:
            raise CustomException(e)
