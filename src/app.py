from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
)

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model path
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "random_forest_improved.joblib"
)

# Load trained model
try:
    model = joblib.load(MODEL_PATH)
    print("Salary Prediction Model Loaded Successfully!")
except Exception as e:
    model = None
    print("Model Loading Error:", e)


# Features used during training
FEATURES = [
    "job_simp",
    "job_seniority",
    "State",
    "Size",
    "Industry",
    "Sector",
    "Revenue",
    "Type of ownership",
    "Rating",
    "desc_len",
    "Python_yn",
    "Spark",
    "AWS",
    "Excel",
    "Founded"
]


def prepare_input(form_data):

    # Collect form inputs
    input_data = {
        "job_simp": form_data.get("job_simp", "data scientist"),
        "job_seniority": form_data.get("job_seniority", "junior"),
        "State": form_data.get("State", "CA"),
        "Size": form_data.get("Size", "10000+"),
        "Industry": form_data.get("Industry", "IT Services"),
        "Sector": form_data.get("Sector", "Information Technology"),
        "Revenue": form_data.get("Revenue", "Unknown"),
        "Type of ownership": form_data.get(
            "Type of ownership", "Company - Private"
        ),
        "Rating": float(form_data.get("Rating", 3.5)),
        "desc_len": int(form_data.get("desc_len", 1000)),
        "Python_yn": int(form_data.get("Python_yn", 1)),
        "Spark": int(form_data.get("Spark", 0)),
        "AWS": int(form_data.get("AWS", 0)),
        "Excel": int(form_data.get("Excel", 1)),
        "Founded": int(form_data.get("Founded", 2000))
    }

    return pd.DataFrame([input_data], columns=FEATURES)


def make_prediction(input_df):

    # Detect model's expected input columns
    expected_columns = getattr(model, "feature_names_in_", None)

    # If model expects original features
    if expected_columns is not None:

        expected_columns = list(expected_columns)

        if all(col in input_df.columns for col in expected_columns):
            prediction_input = input_df[expected_columns]

        else:
            # Create one-hot encoded features
            encoded_input = pd.get_dummies(input_df)

            # Match columns used by the trained model
            prediction_input = encoded_input.reindex(
                columns=expected_columns,
                fill_value=0
            )

    else:
        prediction_input = input_df

    # Predict salary
    prediction_value = model.predict(prediction_input)

    return float(prediction_value[0])


@app.route("/")
def home():

    return render_template(
        "index.html",
        prediction=None,
        error=None
    )


@app.route("/predict", methods=["POST"])
def predict():

    prediction = None
    error = None

    try:

        if model is None:
            raise Exception(
                "Model not loaded. Check models/random_forest_improved.joblib"
            )

        # Prepare input data
        input_df = prepare_input(request.form)

        # Predict salary
        prediction_value = make_prediction(input_df)

        # Display salary in K
        prediction = round(prediction_value, 2)

        print("Input Data:")
        print(input_df)

        print("Predicted Salary:", prediction)

    except Exception as e:

        error = str(e)

        print("Prediction Error:", error)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )