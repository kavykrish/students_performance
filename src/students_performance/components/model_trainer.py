from pathlib import Path
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from students_performance.utils.common import read_yaml
from students_performance.utils.logger import setup_logger
from students_performance.exception import CustomException

logger = setup_logger()


class ModelTrainer:
    def __init__(self, config_path="config/config.yaml"):
        try:
            self.config = read_yaml(config_path)

            self.processed_data_dir = Path("data/processed")
            self.model_dir = Path(self.config["model_training"]["model_dir"])
            self.model_dir.mkdir(parents=True, exist_ok=True)

        except Exception as e:
            raise CustomException(e)

    def train(self):
        """
        Train model and save it
        """
        try:
            logger.info("Starting model training")

            # Load processed data
            X_train = pd.read_csv(self.processed_data_dir / "X_train.csv")
            y_train = pd.read_csv(self.processed_data_dir / "y_train.csv").squeeze()

            # Train model
            model = LinearRegression()
            model.fit(X_train, y_train)

            # Save model
            model_path = self.model_dir / "model.pkl"
            joblib.dump(model, model_path)

            logger.info(f"Model saved at {model_path}")
            print("✅ Model training completed")

            return model_path

        except Exception as e:
            raise CustomException(e)
