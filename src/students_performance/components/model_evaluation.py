from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import r2_score, mean_absolute_error
from students_performance.utils.common import read_yaml
from students_performance.utils.logger import setup_logger
from students_performance.exception import CustomException

logger = setup_logger()


class ModelEvaluation:
    def __init__(self, config_path="config/config.yaml"):
        try:
            self.config = read_yaml(config_path)

            self.model_path = Path(self.config["model_training"]["model_dir"]) / "model.pkl"
            self.processed_data_dir = Path("data/processed")

        except Exception as e:
            raise CustomException(e)

    def evaluate(self):
        try:
            logger.info("Starting model evaluation")

            # Load model
            model = joblib.load(self.model_path)

            # Load test data
            X_test = pd.read_csv(self.processed_data_dir / "X_test.csv")
            y_test = pd.read_csv(self.processed_data_dir / "y_test.csv").squeeze()

            # Predict
            y_pred = model.predict(X_test)

            # Metrics
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)

            logger.info(f"R2 Score: {r2}")
            logger.info(f"MAE: {mae}")

            print(f"\n✅ Model Evaluation")
            print(f"R2 Score : {r2:.4f}")
            print(f"MAE      : {mae:.4f}")

            return r2

        except Exception as e:
            raise CustomException(e)
