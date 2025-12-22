from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load artifacts
model = joblib.load("artifacts/models/model.pkl")
preprocessor = joblib.load("artifacts/preprocessor/preprocessor.pkl")

# Extract encoder feature names
encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
feature_names = encoder.get_feature_names_out()


@app.route("/", methods=["GET", "POST"])
def index():
    encoded_table = None
    prediction = None

    if request.method == "POST":
        try:
            # Collect input
            input_df = pd.DataFrame([{
                "gender": request.form["gender"],
                "race/ethnicity": request.form["race"],
                "parental level of education": request.form["education"],
                "lunch": request.form["lunch"],
                "test preparation course": request.form["test_prep"]
            }])

            # Transform using SAME preprocessor
            input_processed = preprocessor.transform(input_df)

            # Convert to DataFrame with correct feature names
            input_encoded_df = pd.DataFrame(
                input_processed.toarray(),
                columns=feature_names
            )

            # Prediction
            prediction = round(float(model.predict(input_encoded_df)[0]), 2)

            

        except Exception as e:
            encoded_table = f"<p style='color:red;'>Error: {e}</p>"

    return render_template(
        "index.html",
    
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)
