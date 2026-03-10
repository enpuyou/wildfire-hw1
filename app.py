from __future__ import annotations

import json
from pathlib import Path
import os
import joblib

os.environ["OMP_NUM_THREADS"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import torch
import torch.nn as nn


class WildfireMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
PLOTS = ART / "plots"
MODELS = ART / "models"
DATA = ART / "data"


@st.cache_data
def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_markdown(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@st.cache_resource
def load_model(model_name: str):
    file_map = {
        "Logistic Regression": MODELS / "logistic_regression.joblib",
        "Decision Tree": MODELS / "decision_tree.joblib",
        "Random Forest": MODELS / "random_forest.joblib",
        "LightGBM": MODELS / "lightgbm.joblib",
    }
    if model_name in file_map:
        return joblib.load(file_map[model_name])
    return None


@st.cache_resource
def load_mlp():
    checkpoint = torch.load(MODELS / "mlp_torch.pt", map_location="cpu")
    model = WildfireMLP(input_dim=checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    preprocessor = joblib.load(MODELS / "mlp_preprocessor.joblib")
    return model, preprocessor


@st.cache_resource
def load_shap_components():
    metadata = load_json(DATA / "shap_metadata.json")
    best_tree_name = metadata["best_tree_model"]
    model = load_model(best_tree_name)
    bg_raw = pd.read_csv(DATA / "shap_background.csv")
    pre = model.named_steps["preprocessor"]
    tree = model.named_steps["model"]
    bg_t = pre.transform(bg_raw)
    if hasattr(bg_t, "toarray"):
        bg_t = bg_t.toarray()
    explainer = shap.TreeExplainer(tree, data=bg_t)
    return best_tree_name, model, explainer


def load_image(file_name: str):
    path = PLOTS / file_name
    if path.exists():
        st.image(str(path), use_container_width=True)


def make_input_row(input_cfg: dict) -> pd.DataFrame:
    row = {}

    for col, value in input_cfg["numeric_defaults"].items():
        rng = input_cfg["numeric_ranges"][col]
        row[col] = st.slider(
            col,
            min_value=float(rng["min"]),
            max_value=float(rng["max"]),
            value=float(value),
        )

    for col, default in input_cfg["categorical_defaults"].items():
        options = input_cfg["category_options"][col]
        default_idx = options.index(default) if default in options else 0
        row[col] = st.selectbox(col, options=options, index=default_idx)

    return pd.DataFrame([row])


def predict_with_model(model_name: str, row_df: pd.DataFrame) -> tuple[int, float]:
    if model_name == "Neural Network (MLP)":
        model, preprocessor = load_mlp()
        x = preprocessor.transform(row_df)
        if hasattr(x, "toarray"):
            x = x.toarray()
        x_t = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            prob = torch.sigmoid(model(x_t)).numpy().reshape(-1)[0]
        pred = int(prob >= 0.5)
        return pred, float(prob)

    model = load_model(model_name)
    prob = model.predict_proba(row_df)[:, 1][0]
    pred = int(prob >= 0.5)
    return pred, float(prob)


def render_custom_waterfall(row_df: pd.DataFrame):
    best_tree_name, model, explainer = load_shap_components()
    st.caption(f"Waterfall explanation uses best tree model: {best_tree_name}")
    pre = model.named_steps["preprocessor"]
    x_row = pre.transform(row_df)
    if hasattr(x_row, "toarray"):
        x_row = x_row.toarray()

    shap_vals = explainer(x_row)
    fig = plt.figure(figsize=(10, 5))
    shap.plots.waterfall(shap_vals[0], show=False)
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.set_page_config(page_title="US Wildfire Risk Modeling", layout="wide")

    st.title("US Wildfire Risk Modeling: End-to-End ML Workflow")

    required_files = [
        DATA / "dataset_intro.json",
        DATA / "model_comparison.csv",
        DATA / "best_hyperparameters.json",
        DATA / "plot_captions.json",
        DATA / "shap_feature_importance.json",
    ]
    if not all(path.exists() for path in required_files):
        st.error("Artifacts not found. Run training first: `poetry run python -m wildfire_hw1.train`")
        st.stop()

    dataset_intro = load_json(DATA / "dataset_intro.json")
    comparison_df = load_table(DATA / "model_comparison.csv")
    best_params = load_json(DATA / "best_hyperparameters.json")
    captions = load_json(DATA / "plot_captions.json")
    meta = load_json(DATA / "best_model_metadata.json")
    input_cfg = load_json(DATA / "input_defaults.json")
    shap_stats = load_json(DATA / "shap_feature_importance.json")
    writeup_path = ROOT / "FINAL_WRITEUP.md"
    writeup_text = load_markdown(writeup_path) if writeup_path.exists() else ""

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Summary",
            "Descriptive Analytics",
            "Model Performance",
            "Explainability & Interactive Prediction",
            "Final Writeup",
        ]
    )

    with tab1:
        st.header("Dataset and Prediction Task")
        st.write(
            "This project uses the Fire Program Analysis Fire-Occurrence Database (FPA FOD) to predict whether a wildfire becomes a large event. "
            "We define large fires as size classes D through G and train classification models using discovery timing, ignition cause, geospatial location, and ownership context. "
            "The workflow covers data exploration, model tuning, explainability with SHAP, and deployment in a stakeholder-facing app."
        )
        st.write(
            "This problem matters because large fires generate outsized ecological, economic, and public-safety impacts. "
            "Accurate risk scoring can help agencies prioritize preparedness, pre-position resources, and communicate risk earlier in the incident lifecycle. "
            "A transparent model also supports accountable decisions in public-sector operations."
        )
        st.subheader("Approach and Key Findings")
        st.write(
            "The modeling pipeline starts with imbalance-aware preprocessing and a logistic regression baseline, then compares Decision Tree, Random Forest, XGBoost, and a two-hidden-layer neural network. "
            "Hyperparameters are tuned with 5-fold cross-validation where required, and final metrics are evaluated on a held-out 30% test split using random_state=42."
        )
        st.write(
            f"The best overall test-set model is **{meta['best_overall_model']}**, while **{meta['best_tree_model']}** is used for SHAP explainability. "
            "Tree ensembles outperform the linear baseline, indicating meaningful nonlinear interactions among location, timing, and cause features."
        )
        st.json(dataset_intro)

    with tab2:
        st.header("Descriptive Analytics")
        for file_name in [
            "target_distribution.png",
            "viz_fire_size_log_hist.png",
            "viz_cause_vs_target.png",
            "viz_state_vs_target.png",
            "viz_doy_boxplot.png",
            "correlation_heatmap.png",
        ]:
            st.subheader(file_name.replace("_", " ").replace(".png", "").title())
            load_image(file_name)
            st.write(captions.get(file_name, "Caption not found."))

    with tab3:
        st.header("Model Performance")
        st.subheader("Comparison Table")
        st.dataframe(comparison_df, use_container_width=True)

        st.subheader("Key Metric Comparison (F1)")
        load_image("model_f1_comparison.png")
        st.write(captions.get("model_f1_comparison.png", ""))

        st.subheader("ROC Curves")
        load_image("roc_all_models.png")
        st.write(captions.get("roc_all_models.png", ""))

        col1, col2 = st.columns(2)
        with col1:
            load_image("roc_logistic_regression.png")
            load_image("roc_decision_tree.png")
            load_image("roc_random_forest.png")
        with col2:
            load_image("roc_lightgbm.png")
            load_image("roc_mlp.png")
            load_image("decision_tree_visualization.png")

        st.subheader("Best Hyperparameters")
        st.json(best_params)

        st.subheader("Neural Network Training Curves")
        load_image("mlp_loss_curve.png")
        load_image("mlp_accuracy_curve.png")

        best_row = comparison_df.sort_values("F1", ascending=False).iloc[0]
        runner_up = comparison_df.sort_values("F1", ascending=False).iloc[1]
        st.subheader("Interpretation")
        st.write(
            f"By the assignment's key metric (F1), **{best_row['Model']}** performs best with F1={best_row['F1']:.3f} and AUC={best_row['AUC_ROC']:.3f}. "
            f"The runner-up is **{runner_up['Model']}** with F1={runner_up['F1']:.3f}. "
            "This indicates ensemble trees produce the strongest precision-recall balance on the imbalanced large-fire task."
        )
        st.write(
            "A notable trade-off appears in the neural network: it has high overall accuracy but very low recall/F1, meaning it misses most large-fire cases at the default threshold. "
            "For operational risk screening, recall and F1 are more important than accuracy alone because false negatives can be costly."
        )

    with tab4:
        st.header("Explainability")
        load_image("shap_summary_beeswarm.png")
        st.write(captions.get("shap_summary_beeswarm.png", ""))
        load_image("shap_summary_bar.png")
        st.write(captions.get("shap_summary_bar.png", ""))

        st.subheader("SHAP Interpretation (Exact Output)")
        top_features = shap_stats.get("top_features", [])[:5]
        if top_features:
            for feat in top_features:
                st.write(
                    f"- {feat['feature']}: mean |SHAP|={feat['mean_abs_shap']:.4f}, average direction={feat['direction']}"
                )
        st.write(
            "These values come directly from the fitted best tree model and summarize both influence magnitude and the average direction of effect."
        )

        st.header("Interactive Prediction")
        model_options = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "LightGBM",
            "Neural Network (MLP)",
        ]
        selected_model = st.selectbox("Choose model", model_options, index=2)

        st.write("Set input values to estimate the probability of a large wildfire event.")
        row_df = make_input_row(input_cfg)

        if st.button("Predict"):
            pred, prob = predict_with_model(selected_model, row_df)
            outcome = "Large Fire (Class 1)" if pred == 1 else "Non-Large Fire (Class 0)"
            st.success(f"Prediction ({selected_model}): **{outcome}**, probability={prob:.3f}")
            render_custom_waterfall(row_df)

    with tab5:
        if writeup_text:
            st.markdown(writeup_text)
        else:
            st.warning("`FINAL_WRITEUP.md` not found in project root.")


if __name__ == "__main__":
    main()
