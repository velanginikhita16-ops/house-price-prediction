"""
Exploratory Data Analysis for the House Price Prediction dataset.

Produces:
  - outputs/correlation_heatmap.png
  - outputs/categorical_unique_counts.png
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe for headless/CI environments
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "house_prices.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset = pd.read_csv(DATA_PATH)

    print("Dataset shape:", dataset.shape)
    print(dataset.head())

    object_cols = dataset.select_dtypes(include=["object", "string"]).columns
    int_cols = dataset.select_dtypes(include=["int64"]).columns
    float_cols = dataset.select_dtypes(include=["float64"]).columns
    print(f"\nCategorical variables: {len(object_cols)}")
    print(f"Integer variables: {len(int_cols)}")
    print(f"Float variables: {len(float_cols)}")

    # Correlation heatmap of numerical features
    numerical_dataset = dataset.select_dtypes(include=["int64", "float64"])
    plt.figure(figsize=(10, 7))
    sns.heatmap(numerical_dataset.corr(), cmap="BrBG", fmt=".2f", linewidths=1, annot=True)
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    heatmap_path = os.path.join(OUT_DIR, "correlation_heatmap.png")
    plt.savefig(heatmap_path)
    plt.close()
    print(f"\nSaved: {heatmap_path}")

    # Unique-value counts of categorical features
    unique_values = [dataset[col].nunique() for col in object_cols]
    plt.figure(figsize=(8, 5))
    plt.title("Unique Values per Categorical Feature")
    plt.xticks(rotation=45, ha="right")
    sns.barplot(x=list(object_cols), y=unique_values)
    plt.tight_layout()
    bar_path = os.path.join(OUT_DIR, "categorical_unique_counts.png")
    plt.savefig(bar_path)
    plt.close()
    print(f"Saved: {bar_path}")


if __name__ == "__main__":
    main()
