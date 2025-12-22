from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from students_performance.utils.common import read_yaml
from students_performance.utils.logger import setup_logger
from students_performance.exception import CustomException

logger = setup_logger()


class DataPreprocessing:
    def __init__(self, config_path="config/config.yaml"):
        try:
            self.config = read_yaml(config_path)

            self.fe_data_dir = Path(self.config["feature_engineering"]["fe_data_dir"])
            self.processed_data_dir = Path(self.config["data_preprocessing"]["processed_data_dir"])
            self.processed_data_dir.mkdir(parents=True, exist_ok=True)

            self.preprocessor_path = Path("artifacts/preprocessor")
            self.preprocessor_path.mkdir(parents=True, exist_ok=True)

            self.target_column = self.config["data_preprocessing"]["target_column"]
            self.categorical_columns = self.config["data_preprocessing"]["categorical_columns"]

            self.test_size = self.config["model_training"]["test_size"]
            self.random_state = self.config["model_training"]["random_state"]

        except Exception as e:
            raise CustomException(e)

    def initiate_preprocessing(self):
        try:
            logger.info("Starting Data Preprocessing")

            df = pd.read_csv(self.fe_data_dir / "feature_engineered_data.csv")

            X = df.drop(columns=[self.target_column])
            y = df[self.target_column]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state
            )

            # ================= PREPROCESSOR =================
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("cat", cat_pipeline, self.categorical_columns)
                ]
            )

            X_train_p = preprocessor.fit_transform(X_train)
            X_test_p = preprocessor.transform(X_test)

            # ================= SAVE DATA =================
            # Get feature names
            encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
            feature_names = encoder.get_feature_names_out()

            X_train_df = pd.DataFrame(X_train_p.toarray(), columns=feature_names)
            X_test_df = pd.DataFrame(X_test_p.toarray(), columns=feature_names)

            X_train_df.to_csv(self.processed_data_dir / "X_train.csv", index=False)
            X_test_df.to_csv(self.processed_data_dir / "X_test.csv", index=False)

            

            # ================= SAVE PREPROCESSOR =================
            joblib.dump(
                preprocessor,
                self.preprocessor_path / "preprocessor.pkl"
            )

            logger.info("Data preprocessing completed successfully")
            logger.info("Preprocessor saved")

            return self.processed_data_dir

        except Exception as e:
            raise CustomException(e)
