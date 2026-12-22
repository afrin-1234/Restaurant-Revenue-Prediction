
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load Dataset
print("Loading Restaurant Dataset...")

data = pd.read_csv("restaurant_data.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# 2. Check Dataset
print("\nMissing Values:")
print(data.isnull().sum())

if "revenue" not in data.columns:
    raise ValueError("Dataset must contain a 'revenue' column.")

# 3. Separate Features and Target
X = data.drop(columns=["revenue"])
y = data["revenue"]

# 4. Identify Numerical and Categorical Columns
numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Columns:", numerical_columns)
print("Categorical Columns:", categorical_columns)

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

transformers = []

if numerical_columns:
    transformers.append(
        ("numeric", numeric_pipeline, numerical_columns)
    )

if categorical_columns:
    transformers.append(
        ("categorical", categorical_pipeline, categorical_columns)
    )

preprocessor = ColumnTransformer(transformers)

# 6. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 7. Machine Learning Models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )
}

# 8. Model Comparison
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = {}

print("\nTraining Models...")

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    rmse = -scores.mean()

    results[name] = rmse

    print(f"{name}: RMSE = {rmse:.2f}")

# 9. Select Best Model
best_model_name = min(results, key=results.get)

print("\nBest Model:", best_model_name)

# 10. Train Best Model
best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", models[best_model_name])
])

best_model.fit(X_train, y_train)

# 11. Test Model
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# 12. Save Model
joblib.dump(best_model, "model.pkl")

# 13. Save Metrics
metrics = {
    "best_model": best_model_name,
    "mae": float(mae),
    "rmse": float(rmse),
    "r2_score": float(r2),
    "model_comparison": {
        name: float(score)
        for name, score in results.items()
    }
}

with open("metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# 14. Final Results
print("\n========== MODEL RESULTS ==========")
print("Best Model:", best_model_name)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("\nModel saved successfully!")
print("Training completed!")
