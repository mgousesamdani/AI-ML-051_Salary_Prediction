import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ==========================================
# IMPROVED SALARY PREDICTION TRAINING
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv("dataset/processed_salary_data.csv")

# ==========================================
# FEATURE ENGINEERING
# ==========================================

print("Creating job seniority feature...")

def extract_seniority(title):
    title = str(title).lower()

    if any(word in title for word in ["director", "manager", "head"]):
        return "Manager"

    elif any(word in title for word in ["principal", "staff", "lead"]):
        return "Lead"

    elif any(word in title for word in ["senior", "sr.", "sr "]):
        return "Senior"

    elif any(word in title for word in ["junior", "jr.", "jr "]):
        return "Junior"

    return "Mid-Level"


df["job_seniority"] = df["Job Title"].apply(extract_seniority)

# ==========================================
# FEATURES
# ==========================================

categorical_features = [
    "job_simp",
    "job_seniority",
    "State",
    "Size",
    "Industry",
    "Sector",
    "Revenue",
    "Type of ownership"
]

numerical_features = [
    "Rating",
    "desc_len",
    "Python_yn",
    "Spark",
    "AWS",
    "Excel",
    "Founded"
]

features = categorical_features + numerical_features

# Handle categorical missing values
for col in categorical_features:
    df[col] = df[col].fillna("Unknown").astype(str)

    df[col] = df[col].replace(
        ["-1", "Unknown / Non-Applicable", "nan"],
        "Unknown"
    )

# Handle numerical values
for col in numerical_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.loc[df["Founded"] <= 0, "Founded"] = np.nan

# Target
df["avg_salary"] = pd.to_numeric(
    df["avg_salary"],
    errors="coerce"
)

df = df.dropna(subset=["avg_salary"])

X = df[features].copy()
y = df["avg_salary"].copy()

print("Dataset shape:", X.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================
# PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer(
    [
        ("num", numeric_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ],
    sparse_threshold=0
)

# ==========================================
# LINEAR REGRESSION
# ==========================================

print("\nTraining Linear Regression...")

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

lr_pipeline.fit(X_train, y_train)

lr_predictions = lr_pipeline.predict(X_test)

# ==========================================
# RANDOM FOREST
# ==========================================

print("\nTraining Random Forest...")

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=250,
        random_state=42,
        n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_predictions = rf_pipeline.predict(X_test)

# ==========================================
# EXTRA TREES
# ==========================================

print("\nTraining Extra Trees...")

et_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", ExtraTreesRegressor(
        n_estimators=250,
        random_state=42,
        n_jobs=-1
    ))
])

et_pipeline.fit(X_train, y_train)

et_predictions = et_pipeline.predict(X_test)
# ==========================================
# GRADIENT BOOSTING HYPERPARAMETER TUNING
# ==========================================

print("\nTuning Gradient Boosting...")

gb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(
        random_state=42
    ))
])

gb_params = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__max_depth": [2, 3, 4],
    "model__min_samples_leaf": [2, 3, 5, 8],
    "model__subsample": [0.8, 0.9, 1.0],
    "model__max_features": [None, "sqrt"]
}

gb_search = RandomizedSearchCV(
    estimator=gb_pipeline,
    param_distributions=gb_params,
    n_iter=10,
    cv=3,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

gb_search.fit(X_train, y_train)

gb_best_model = gb_search.best_estimator_

gb_predictions = gb_best_model.predict(X_test)

print("\nBest Gradient Boosting Parameters:")
print(gb_search.best_params_)
# ==========================================
# RANDOM FOREST HYPERPARAMETER TUNING
# ==========================================

print("\nTuning Random Forest...")

param_distributions = {
    "model__n_estimators": [150, 250, 350],
    "model__max_depth": [None, 10, 15, 20],
    "model__min_samples_split": [2, 4, 6, 10],
    "model__min_samples_leaf": [1, 2, 3, 5],
    "model__max_features": ["sqrt", 0.7, 1.0]
}

search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_distributions,
    n_iter=10,
    cv=3,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

best_rf_model = search.best_estimator_

best_rf_predictions = best_rf_model.predict(X_test)

print("\nBest Random Forest Parameters:")
print(search.best_params_)

# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(name, y_true, predictions):

    r2 = r2_score(y_true, predictions)

    mse = mean_squared_error(y_true, predictions)

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(mse)

    print(f"\n========== {name} ==========")

    print(f"R2 Score : {r2:.4f}")
    print(f"MSE      : {mse:.4f}")
    print(f"MAE      : ${mae:.2f}K")
    print(f"RMSE     : ${rmse:.2f}K")

    return {
        "Model": name,
        "R2": r2,
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse
    }


results = []

results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        lr_predictions
    )
)

results.append(
    evaluate_model(
        "Random Forest Baseline",
        y_test,
        rf_predictions
    )
)

results.append(
    evaluate_model(
        "Extra Trees",
        y_test,
        et_predictions
    )
)

results.append(
    evaluate_model(
        "Random Forest Tuned",
        y_test,
        best_rf_predictions
    )
)
results.append(
    evaluate_model(
        "Gradient Boosting",
        y_test,
        gb_predictions
    )
)
# ==========================================
# SELECT BEST MODEL
# ==========================================

print("\nSelecting best model...")

models = {
    "Linear Regression": lr_pipeline,
    "Random Forest Baseline": rf_pipeline,
    "Extra Trees": et_pipeline,
    "Random Forest Tuned": best_rf_model,
    "Gradient Boosting": gb_best_model
}

results_df = pd.DataFrame(results)

best_model_name = results_df.loc[
    results_df["R2"].idxmax(),
    "Model"
]

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# ==========================================
# SAVE MODELS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

joblib.dump(
    best_model,
    "models/random_forest_improved.joblib"
)

joblib.dump(
    lr_pipeline,
    "models/linear_regression_improved.joblib"
)

# ==========================================
# SAVE RESULTS
# ==========================================

results_df.to_csv(
    "outputs/improved_model_comparison.csv",
    index=False
)

prediction_results = pd.DataFrame({
    "Actual_Salary": y_test.values,
    "Linear_Regression_Predicted": lr_predictions,
    "Random_Forest_Baseline": rf_predictions,
    "Extra_Trees_Predicted": et_predictions,
    "Random_Forest_Tuned": best_rf_predictions
})

prediction_results.to_csv(
    "outputs/improved_predictions.csv",
    index=False
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

if hasattr(
    best_model.named_steps["model"],
    "feature_importances_"
):

    feature_names = best_model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    importance_values = best_model.named_steps[
        "model"
    ].feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        "outputs/improved_feature_importance.csv",
        index=False
    )

    print("\nTop 10 Feature Importance:")
    print(importance_df.head(10))

# ==========================================
# FINAL
# ==========================================

print("\n==========================================")
print("IMPROVED TRAINING COMPLETED")
print("==========================================")

print("Best Model:", best_model_name)

print(
    "Best R2 Score:",
    round(
        results_df["R2"].max(),
        4
    )
)

print("Model saved: models/random_forest_improved.joblib")
print("Results saved: outputs/")