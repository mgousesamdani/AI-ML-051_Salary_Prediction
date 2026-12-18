
import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "eda")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading prediction results...")

# Load saved test predictions
predictions_path = os.path.join(
    BASE_DIR, "outputs", "improved_predictions.csv"
)

df = pd.read_csv(predictions_path)

print("Columns:", df.columns.tolist())
print("Shape:", df.shape)

# Detect actual and predicted columns
actual_col = next(
    (col for col in df.columns if "actual" in col.lower()),
    None
)

predicted_col = next(
    (col for col in df.columns if "tuned" in col.lower() and "pred" in col.lower()),
    None
)

if predicted_col is None:
    predicted_col = next(
        (col for col in df.columns if "pred" in col.lower()),
        None
    )

if actual_col is None or predicted_col is None:
    raise ValueError(
        "Could not identify actual/predicted columns. "
        "Check improved_predictions.csv columns."
    )

y_actual = df[actual_col]
y_pred = df[predicted_col]

# Metrics
r2 = r2_score(y_actual, y_pred)
mae = mean_absolute_error(y_actual, y_pred)
rmse = np.sqrt(mean_squared_error(y_actual, y_pred))

print("\n========== MODEL EVALUATION ==========")
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : ${mae:.2f}K")
print(f"RMSE     : ${rmse:.2f}K")

# 1. Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_actual, y_pred, alpha=0.4)

min_val = min(y_actual.min(), y_pred.min())
max_val = max(y_actual.max(), y_pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    linestyle="--"
)

plt.xlabel("Actual Salary (K)")
plt.ylabel("Predicted Salary (K)")
plt.title("Actual vs Predicted Salary - Tuned Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "09_actual_vs_predicted.png"),
    dpi=300
)
plt.close()

# 2. Residual Plot
residuals = y_actual - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.4)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Salary (K)")
plt.ylabel("Residuals (K)")
plt.title("Residual Plot - Tuned Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "10_residual_plot.png"),
    dpi=300
)
plt.close()

# 3. Model Comparison
comparison_path = os.path.join(
    BASE_DIR, "outputs", "improved_model_comparison.csv"
)

comparison = pd.read_csv(comparison_path)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=comparison,
    x="Model",
    y="R2"
)

plt.title("R2 Score Model Comparison")
plt.ylabel("R2 Score")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "11_model_comparison.png"),
    dpi=300
)
plt.close()

# 4. Feature Importance
importance_path = os.path.join(
    BASE_DIR, "outputs", "improved_feature_importance.csv"
)

importance = pd.read_csv(importance_path)

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Feature Importance - Tuned Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "12_feature_importance.png"),
    dpi=300
)
plt.close()

print("\n====================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("4 graphs saved in outputs/eda/")
print("====================================")
