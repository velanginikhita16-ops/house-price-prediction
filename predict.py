"""
Loads the trained model from outputs/model.pkl and predicts the sale price
for one or more new houses.
"""

import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "outputs", "model.pkl")

# Example new house(s) to price -- edit these values, or load a CSV instead.
SAMPLE_HOUSES = pd.DataFrame([
    {
        "MSSubClass": 60, "MSZoning": "RL", "LotArea": 9500, "LotConfig": "Inside",
        "BldgType": "1Fam", "OverallCond": 6, "YearBuilt": 2005, "YearRemodAdd": 2005,
        "Exterior1st": "VinylSd", "BsmtFinSF2": 0, "TotalBsmtSF": 1100,
    },
    {
        "MSSubClass": 20, "MSZoning": "RM", "LotArea": 6000, "LotConfig": "Corner",
        "BldgType": "Twnhs", "OverallCond": 4, "YearBuilt": 1965, "YearRemodAdd": 1990,
        "Exterior1st": "HdBoard", "BsmtFinSF2": 100, "TotalBsmtSF": 800,
    },
])


def main():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    encoder = bundle["encoder"]
    feature_columns = bundle["feature_columns"]

    object_cols = SAMPLE_HOUSES.select_dtypes(include=["object", "string"]).columns.tolist()
    encoded = pd.DataFrame(
        encoder.transform(SAMPLE_HOUSES[object_cols]),
        columns=encoder.get_feature_names_out(),
    )
    numeric = SAMPLE_HOUSES.drop(columns=object_cols).reset_index(drop=True)
    X_new = pd.concat([numeric, encoded], axis=1)
    X_new = X_new.reindex(columns=feature_columns, fill_value=0)

    predictions = model.predict(X_new)
    for i, price in enumerate(predictions):
        print(f"House {i + 1}: predicted SalePrice = ${price:,.0f}")


if __name__ == "__main__":
    main()
