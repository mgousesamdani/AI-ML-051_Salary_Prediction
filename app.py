
import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_improved.joblib"
)

model = joblib.load(MODEL_PATH)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        job_title = request.form.get("Job Title", "Data Scientist")
        job_simp = request.form.get("job_simp", "data scientist")
        job_seniority = request.form.get("job_seniority", "mid-level")
        state = request.form.get("State", "CA")
        size = request.form.get("Size", "1001 to 5000 employees")
        industry = request.form.get("Industry", "Information Technology")
        sector = request.form.get("Sector", "Information Technology")
        revenue = request.form.get("Revenue", "Unknown")
        ownership = request.form.get(
            "Type of ownership", "Company - Private"
        )

        rating = float(request.form.get("Rating", 3.5))
        desc_len = int(request.form.get("desc_len", 1000))
        founded = int(request.form.get("Founded", 2000))

        python_yn = int(request.form.get("Python_yn", 1))
        spark = int(request.form.get("Spark", 0))
        aws = int(request.form.get("AWS", 0))
        excel = int(request.form.get("Excel", 0))

        input_data = pd.DataFrame([{
            "job_simp": job_simp,
            "job_seniority": job_seniority,
            "State": state,
            "Size": size,
            "Industry": industry,
            "Sector": sector,
            "Revenue": revenue,
            "Type of ownership": ownership,
            "Rating": rating,
            "desc_len": desc_len,
            "Python_yn": python_yn,
            "Spark": spark,
            "AWS": aws,
            "Excel": excel,
            "Founded": founded
        }])

        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"Estimated Salary: ${prediction:.2f}K"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
