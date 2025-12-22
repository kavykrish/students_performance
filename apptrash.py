from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load model
MODEL_PATH = "artifacts/models/model.pkl"
model = joblib.load(MODEL_PATH)

# Load training columns (IMPORTANT for correct encoding shape)
X_COLUMNS = pd.read_csv("data/processed/X_train.csv").columns.tolist()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = 0

    if request.method == "POST":
        try:
            # Collect form data
            gender = request.form["gender"]
            race = request.form["race"]
            education = request.form["education"]
            lunch = request.form["lunch"]
            test_prep = request.form["test_prep"]

            # Create raw input dataframe
            input_df = pd.DataFrame([{
                "gender": gender,
                "race/ethnicity": race,
                "parental level of education": education,
                "lunch": lunch,
                "test preparation course": test_prep
            }])

            # One-hot encode manually to match training
            input_encoded = pd.get_dummies(input_df)

            # Align columns with training data
            input_encoded = input_encoded.reindex(columns=X_COLUMNS, fill_value=0)

            # Predict
            prediction = round(float(model.predict(input_encoded)[0]), 2)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    a=np.random.rand()
    prediction=prediction+a
    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
