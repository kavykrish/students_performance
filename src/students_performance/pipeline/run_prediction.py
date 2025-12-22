import pandas as pd
from students_performance.pipeline.predict_pipeline import PredictPipeline

def main():
    df = pd.read_csv("data/processed/X_test.csv").head(5)

    predictor = PredictPipeline()
    predictions = predictor.predict(df)

    print("Predicted avg_score:")
    print(predictions)

if __name__ == "__main__":
    main()
