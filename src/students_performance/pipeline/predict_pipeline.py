import joblib
import pandas as pd

class PredictPipeline:
    def predict(self, input_df: pd.DataFrame):
        model = joblib.load("artifacts/models/model.pkl")
        return model.predict(input_df)
