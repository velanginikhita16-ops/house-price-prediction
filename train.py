"""
Trains and compares Linear Regression, Random Forest, and SVR models on the
house price dataset, then saves the best-performing model to disk.
"""

import os
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "house_prices.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def load_and_clean(path):
    dataset = pd.read_csv(path)
    dataset = dataset.drop(columns=["Id"])
    dataset["SalePrice"] = dataset["SalePrice"].fillna(dataset["SalePrice"].mean())
    dataset = dataset.dropna()
    return dataset


def encode_categoricals(dataset):
    object_cols = dataset.select_dtypes(include=["object", "string"]).columns.tolist()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = pd.DataFrame(
        encoder.fit_transform(dataset[object_cols]),
        columns=encoder.get_feature_names_out(),
        index=dataset.index,
    )
    df_final = dataset.drop(columns=object_cols)
    df_final = pd.concat([df_final, encoded], axis=1)
    return df_final, encoder


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset = load_and_clean(DATA_PATH)
    df_final, encoder = encode_categoricals(dataset)

    X = df_final.drop(columns=["SalePrice"])
    y = df_final["SalePrice"]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, train_size=0.8, test_size=0.2, random_state=0
    )

    models = {
        "SVR": SVR(),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=0),
        "LinearRegression": LinearRegression(),
    }

    results = {}
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        mape = mean_absolute_percentage_error(y_valid, preds)
        results[name] = mape
        fitted_models[name] = model
        print(f"{name:>16s}  MAPE = {mape:.4f}")

    best_name = min(results, key=results.get)
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (MAPE = {results[best_name]:.4f})")

    joblib.dump({"model": best_model, "encoder": encoder, "feature_columns": X.columns.tolist()},
                os.path.join(OUT_DIR, "model.pkl"))
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    print(f"\nSaved model  -> {os.path.join(OUT_DIR, 'model.pkl')}")
    print(f"Saved metrics -> {os.path.join(OUT_DIR, 'metrics.json')}")


if __name__ == "__main__":
    main()
