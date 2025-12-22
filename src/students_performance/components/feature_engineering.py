from pathlib import Path
import pandas as pd

from students_performance.utils.common import read_yaml
from students_performance.utils.logger import setup_logger
from students_performance.exception import CustomException

logger = setup_logger()


class FeatureEngineering:
    def __init__(self, config_path="config/config.yaml"):
        try:
            self.config = read_yaml(config_path)
            self.raw_data_dir = Path(self.config["data_ingestion"]["raw_data_dir"])
            self.fe_data_dir = Path(self.config["feature_engineering"]["fe_data_dir"])
            self.fe_data_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise CustomException(e)

    def initiate_feature_engineering(self):
        try:
            logger.info("Starting Feature Engineering")

            csv_file = list(self.raw_data_dir.glob("*.csv"))[0]
            df = pd.read_csv(csv_file)

            score_cols = ["math score", "reading score", "writing score"]
            df["avg_score"] = df[score_cols].mean(axis=1)
            df.drop(columns=score_cols, inplace=True)

            fe_path = self.fe_data_dir / "feature_engineered_data.csv"
            df.to_csv(fe_path, index=False)

            logger.info("Feature engineering completed")
            return fe_path

        except Exception as e:
            raise CustomException(e)
