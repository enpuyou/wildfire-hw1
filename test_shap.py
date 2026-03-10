import sys
from pathlib import Path

ROOT = Path("/Users/enpuyou/Documents/grad school/winter 2026/MSIS 522 ML/wildfire-hw1")
sys.path.append(str(ROOT))

import pandas as pd
import json
import joblib
import shap

DATA = ROOT / "artifacts/data"
MODELS = ROOT / "artifacts/models"

def main():
    metadata = json.load(open(DATA / "shap_metadata.json"))
    best_tree_name = metadata["best_tree_model"]
    print(f"Best tree model: {best_tree_name}")

    file_map = {
        "Logistic Regression": MODELS / "logistic_regression.joblib",
        "Decision Tree": MODELS / "decision_tree.joblib",
        "Random Forest": MODELS / "random_forest.joblib",
        "LightGBM": MODELS / "lightgbm.joblib",
    }
    model = joblib.load(file_map[best_tree_name])

    bg_raw = pd.read_csv(DATA / "shap_background.csv")
    pre = model.named_steps["preprocessor"]
    tree = model.named_steps["model"]
    bg_t = pre.transform(bg_raw)
    if hasattr(bg_t, "toarray"):
        bg_t = bg_t.toarray()

    print("Creating explainer...")
    explainer = shap.TreeExplainer(tree, data=bg_t)
    print("Explainer created.")

    # create a mockup row
    input_cfg = json.load(open(DATA / "input_defaults.json"))
    row = {**input_cfg["numeric_defaults"], **input_cfg["categorical_defaults"]}
    row_df = pd.DataFrame([row])
    x_row = pre.transform(row_df)
    if hasattr(x_row, "toarray"):
        x_row = x_row.toarray()

    print("Computing shap values...")
    shap_vals = explainer(x_row)
    print("Computed shap values!")

    print("Predicting with model...")
    prob = model.predict_proba(row_df)
    print("Computed probability!", prob)

if __name__ == "__main__":
    main()
