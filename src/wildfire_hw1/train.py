from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "FPA_FOD_20170508.sqlite"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODELS_DIR = ARTIFACTS_DIR / "models"
DATA_DIR = ARTIFACTS_DIR / "data"

FEATURE_COLUMNS = [
    "FIRE_YEAR",
    "DISCOVERY_DOY",
    "DISCOVERY_TIME",
    "STAT_CAUSE_DESCR",
    "LATITUDE",
    "LONGITUDE",
    "OWNER_DESCR",
    "STATE",
]

NUMERIC_FEATURES = ["FIRE_YEAR", "DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE"]
CATEGORICAL_FEATURES = ["STAT_CAUSE_DESCR", "OWNER_DESCR", "STATE"]
TARGET_COLUMN = "IS_LARGE_FIRE"


def set_seed() -> None:
    np.random.seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


@dataclass
class ModelResult:
    model_name: str
    metrics: dict
    best_params: dict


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


def ensure_dirs() -> None:
    for path in [ARTIFACTS_DIR, PLOTS_DIR, MODELS_DIR, DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_sample(sample_size: int = 20000) -> pd.DataFrame:
    query = f"""
    SELECT
        FIRE_YEAR,
        DISCOVERY_DOY,
        DISCOVERY_TIME,
        STAT_CAUSE_DESCR,
        LATITUDE,
        LONGITUDE,
        OWNER_DESCR,
        STATE,
        FIRE_SIZE,
        FIRE_SIZE_CLASS
    FROM Fires
    WHERE FIRE_SIZE IS NOT NULL
      AND FIRE_SIZE_CLASS IS NOT NULL
      AND DISCOVERY_DOY IS NOT NULL
      AND LATITUDE IS NOT NULL
      AND LONGITUDE IS NOT NULL
      AND STATE IS NOT NULL
      AND STAT_CAUSE_DESCR IS NOT NULL
      AND OWNER_DESCR IS NOT NULL
    ORDER BY RANDOM()
    LIMIT {sample_size}
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def parse_discovery_time(value: str | None) -> float:
    if value is None:
        return np.nan
    value = str(value).strip()
    if value == "" or value.lower() == "none":
        return np.nan
    digits = "".join(ch for ch in value if ch.isdigit())
    if digits == "":
        return np.nan
    digits = digits.zfill(4)
    hour = int(digits[:2])
    minute = int(digits[2:4])
    if hour > 23 or minute > 59:
        return np.nan
    return hour + minute / 60.0


def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["DISCOVERY_HOUR"] = df["DISCOVERY_TIME"].apply(parse_discovery_time)
    df[TARGET_COLUMN] = df["FIRE_SIZE_CLASS"].isin(["D", "E", "F", "G"]).astype(int)
    df = df.drop(columns=["DISCOVERY_TIME", "FIRE_SIZE_CLASS"])
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC_ROC": float(roc_auc_score(y_true, y_prob)),
    }


def save_target_plot(df: pd.DataFrame) -> str:
    plt.figure(figsize=(7, 4))
    sns.countplot(x=TARGET_COLUMN, data=df, hue=TARGET_COLUMN, legend=False, palette="viridis")
    plt.title("Target Distribution: Large Fire (1) vs Non-Large Fire (0)")
    plt.xlabel("Is Large Fire")
    plt.ylabel("Count")
    path = PLOTS_DIR / "target_distribution.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return "Large fires are the minority class, so we use F1 and AUC as key evaluation metrics and class balancing during training."


def save_feature_plots(df: pd.DataFrame) -> dict[str, str]:
    captions: dict[str, str] = {}

    plt.figure(figsize=(8, 4))
    sns.histplot(df["FIRE_SIZE"], bins=80, kde=True)
    plt.xscale("log")
    plt.title("Fire Size Distribution (log scale)")
    plt.xlabel("Fire Size (acres, log scale)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "viz_fire_size_log_hist.png", dpi=150)
    plt.close()
    captions["viz_fire_size_log_hist.png"] = (
        "Fire size is highly right-skewed: most events are small, while a limited number of very large fires drive the upper tail. "
        "This confirms the need for robust classification thresholds and imbalance-aware metrics."
    )

    plt.figure(figsize=(8, 4))
    order = (
        df.groupby("STAT_CAUSE_DESCR")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
        .index
    )
    sns.barplot(
        data=df,
        x="STAT_CAUSE_DESCR",
        y=TARGET_COLUMN,
        hue="STAT_CAUSE_DESCR",
        order=order,
        estimator=np.mean,
        errorbar=None,
        legend=False,
        palette="mako",
    )
    plt.xticks(rotation=45, ha="right")
    plt.title("Large-Fire Rate by Cause")
    plt.xlabel("Cause")
    plt.ylabel("Large Fire Rate")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "viz_cause_vs_target.png", dpi=150)
    plt.close()
    captions["viz_cause_vs_target.png"] = (
        "Large-fire incidence differs substantially by ignition cause, indicating that cause categories add predictive signal. "
        "These differences suggest operational prevention and response strategies can be targeted by likely cause type."
    )

    plt.figure(figsize=(8, 4))
    state_order = df["STATE"].value_counts().head(12).index
    sns.barplot(
        data=df[df["STATE"].isin(state_order)],
        x="STATE",
        y=TARGET_COLUMN,
        hue="STATE",
        estimator=np.mean,
        errorbar=None,
        legend=False,
        palette="crest",
    )
    plt.title("Large-Fire Rate Across Top 12 States by Incident Count")
    plt.xlabel("State")
    plt.ylabel("Large Fire Rate")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "viz_state_vs_target.png", dpi=150)
    plt.close()
    captions["viz_state_vs_target.png"] = (
        "Large-fire rates vary across high-volume states, supporting location-aware modeling. "
        "Geographic heterogeneity likely reflects climate, vegetation, policy, and suppression resource differences."
    )

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x=TARGET_COLUMN, y="DISCOVERY_DOY", hue=TARGET_COLUMN, legend=False, palette="Set2")
    plt.title("Seasonality: Discovery Day of Year by Target Class")
    plt.xlabel("Is Large Fire")
    plt.ylabel("Discovery Day of Year")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "viz_doy_boxplot.png", dpi=150)
    plt.close()
    captions["viz_doy_boxplot.png"] = (
        "Seasonality contributes to fire risk: the distribution of discovery day differs between large and non-large fires. "
        "This temporal separation indicates calendar effects should be included in production scoring."
    )

    corr_df = df[["FIRE_YEAR", "DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE", "FIRE_SIZE"]].copy()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()
    captions["correlation_heatmap.png"] = (
        "The strongest pairwise relationships are between spatial coordinates and fire size-related variation. "
        "Correlation levels are moderate overall, which supports using nonlinear models in addition to linear baselines."
    )

    return captions


def plot_roc_curve(y_test: np.ndarray, prob: np.ndarray, model_name: str, file_name: str) -> None:
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / file_name, dpi=150)
    plt.close()


def fit_sklearn_model(
    model_name: str,
    estimator,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_name: str,
) -> tuple[ModelResult, Pipeline, np.ndarray]:
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )

    if param_grid:
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=5,
            n_jobs=1,
            verbose=1,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_params = grid.best_params_
    else:
        best_model = pipeline.fit(X_train, y_train)
        best_params = {}

    pred = best_model.predict(X_test)
    prob = best_model.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test.to_numpy(), pred, prob)

    joblib.dump(best_model, MODELS_DIR / f"{save_name}.joblib")
    result = ModelResult(model_name=model_name, metrics=metrics, best_params=best_params)
    return result, best_model, prob


def train_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[ModelResult, np.ndarray]:
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    if hasattr(X_train_t, "toarray"):
        X_train_t = X_train_t.toarray()
        X_test_t = X_test_t.toarray()

    X_train_t = X_train_t.astype(np.float32)
    X_test_t = X_test_t.astype(np.float32)

    idx = np.arange(X_train_t.shape[0])
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(idx)
    split = int(0.8 * len(idx))
    train_idx, val_idx = idx[:split], idx[split:]

    X_tr = torch.tensor(X_train_t[train_idx])
    y_tr = torch.tensor(y_train.to_numpy()[train_idx].astype(np.float32)).view(-1, 1)
    X_val = torch.tensor(X_train_t[val_idx])
    y_val = torch.tensor(y_train.to_numpy()[val_idx].astype(np.float32)).view(-1, 1)

    model = WildfireMLP(input_dim=X_train_t.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    n_epochs = 20
    batch_size = 256

    for _ in range(n_epochs):
        model.train()
        epoch_losses = []
        correct = 0
        total = 0

        perm = torch.randperm(X_tr.size(0))
        for i in range(0, X_tr.size(0), batch_size):
            batch_idx = perm[i : i + batch_size]
            xb = X_tr[batch_idx]
            yb = y_tr[batch_idx]

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == yb).sum().item()
            total += yb.numel()

        train_loss = float(np.mean(epoch_losses))
        train_acc = correct / total if total else 0.0

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_probs = torch.sigmoid(val_logits)
            val_preds = (val_probs >= 0.5).float()
            val_acc = (val_preds == y_val).sum().item() / y_val.numel()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

    X_test_tensor = torch.tensor(X_test_t)
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs = torch.sigmoid(test_logits).numpy().reshape(-1)
    test_preds = (test_probs >= 0.5).astype(int)

    metrics = classification_metrics(y_test.to_numpy(), test_preds, test_probs)

    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("MLP Training History - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mlp_loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(history["train_acc"], label="Train Accuracy")
    plt.plot(history["val_acc"], label="Validation Accuracy")
    plt.title("MLP Training History - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mlp_accuracy_curve.png", dpi=150)
    plt.close()

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": X_train_t.shape[1],
            "history": history,
        },
        MODELS_DIR / "mlp_torch.pt",
    )
    joblib.dump(preprocessor, MODELS_DIR / "mlp_preprocessor.joblib")

    return ModelResult("Neural Network (MLP)", metrics, {"epochs": n_epochs, "batch_size": batch_size, "lr": 0.001}), test_probs


def run_shap(best_tree_name: str, X_train: pd.DataFrame, X_test: pd.DataFrame, tree_model: Pipeline) -> None:
    pre = tree_model.named_steps["preprocessor"]
    model = tree_model.named_steps["model"]

    bg_raw = X_train.sample(n=min(500, len(X_train)), random_state=RANDOM_STATE)
    bg_t = pre.transform(bg_raw)
    x_test_t = pre.transform(X_test)

    if hasattr(bg_t, "toarray"):
        bg_t = bg_t.toarray()
    if hasattr(x_test_t, "toarray"):
        x_test_t = x_test_t.toarray()

    feature_names = pre.get_feature_names_out().tolist()
    feature_names_arr = np.array(feature_names)
    explainer = shap.TreeExplainer(model, data=bg_t)

    eval_size = min(1000, x_test_t.shape[0])
    shap_values = explainer(x_test_t[:eval_size], check_additivity=False)

    shap.summary_plot(shap_values, x_test_t[:eval_size], feature_names=feature_names_arr, show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_values, x_test_t[:eval_size], feature_names=feature_names_arr, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    high_risk_idx = int(np.argmax(model.predict_proba(x_test_t)[:, 1]))
    shap_one = explainer(x_test_t[high_risk_idx : high_risk_idx + 1], check_additivity=False)
    shap.plots.waterfall(shap_one[0], show=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_waterfall_example.png", dpi=150, bbox_inches="tight")
    plt.close()

    bg_raw.to_csv(DATA_DIR / "shap_background.csv", index=False)

    shap_matrix = shap_values.values
    if shap_matrix.ndim == 3:
        shap_matrix = shap_matrix[:, :, 1]

    mean_abs = np.abs(shap_matrix).mean(axis=0)
    mean_signed = shap_matrix.mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:10]
    top_features = []
    for idx in top_idx:
        direction = "increases risk" if mean_signed[idx] > 0 else "decreases risk"
        top_features.append(
            {
                "feature": feature_names[idx],
                "mean_abs_shap": float(mean_abs[idx]),
                "mean_signed_shap": float(mean_signed[idx]),
                "direction": direction,
            }
        )

    with open(DATA_DIR / "shap_feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "top_features": top_features,
                "waterfall_example_index": high_risk_idx,
                "waterfall_example_probability": float(model.predict_proba(x_test_t)[high_risk_idx, 1]),
            },
            f,
            indent=2,
        )

    with open(DATA_DIR / "shap_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_tree_model": best_tree_name,
                "feature_names": feature_names,
            },
            f,
            indent=2,
        )


def main() -> None:
    ensure_dirs()
    set_seed()

    raw_df = load_sample(sample_size=20000)
    df = prepare_dataframe(raw_df)

    intro = {
        "dataset_name": "FPA FOD Wildfires (Kaggle)",
        "source": "https://www.kaggle.com/datasets/rtatman/188-million-us-wildfires",
        "rows_used": int(df.shape[0]),
        "num_features": int(len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET_COLUMN,
        "target_definition": "1 if FIRE_SIZE_CLASS in [D, E, F, G], else 0",
        "class_balance": df[TARGET_COLUMN].value_counts(normalize=True).to_dict(),
    }
    with open(DATA_DIR / "dataset_intro.json", "w", encoding="utf-8") as f:
        json.dump(intro, f, indent=2)

    captions = {}
    captions["target_distribution.png"] = save_target_plot(df)
    captions.update(save_feature_plots(df))

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    defaults = {
        "numeric_defaults": {col: float(X_train[col].median()) for col in NUMERIC_FEATURES},
        "categorical_defaults": {col: X_train[col].mode().iat[0] for col in CATEGORICAL_FEATURES},
        "category_options": {
            col: sorted(X_train[col].dropna().astype(str).value_counts().head(40).index.tolist())
            for col in CATEGORICAL_FEATURES
        },
        "numeric_ranges": {
            col: {"min": float(X_train[col].quantile(0.01)), "max": float(X_train[col].quantile(0.99))}
            for col in NUMERIC_FEATURES
        },
    }
    with open(DATA_DIR / "input_defaults.json", "w", encoding="utf-8") as f:
        json.dump(defaults, f, indent=2)

    results: list[ModelResult] = []
    roc_probs: dict[str, np.ndarray] = {}

    logistic_result, logistic_model, logistic_prob = fit_sklearn_model(
        model_name="Logistic Regression",
        estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        param_grid={},
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        save_name="logistic_regression",
    )
    results.append(logistic_result)
    roc_probs[logistic_result.model_name] = logistic_prob
    plot_roc_curve(y_test.to_numpy(), logistic_prob, logistic_result.model_name, "roc_logistic_regression.png")

    dt_result, dt_model, dt_prob = fit_sklearn_model(
        model_name="Decision Tree",
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        param_grid={
            "model__max_depth": [3, 5, 7, 10],
            "model__min_samples_leaf": [5, 10, 20, 50],
        },
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        save_name="decision_tree",
    )
    results.append(dt_result)
    roc_probs[dt_result.model_name] = dt_prob
    plot_roc_curve(y_test.to_numpy(), dt_prob, dt_result.model_name, "roc_decision_tree.png")

    plt.figure(figsize=(24, 10))
    plot_tree(
        dt_model.named_steps["model"],
        max_depth=3,
        filled=True,
        fontsize=7,
        feature_names=dt_model.named_steps["preprocessor"].get_feature_names_out(),
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "decision_tree_visualization.png", dpi=150)
    plt.close()

    rf_result, rf_model, rf_prob = fit_sklearn_model(
        model_name="Random Forest",
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced_subsample", n_jobs=1),
        param_grid={
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [3, 5, 8],
        },
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        save_name="random_forest",
    )
    results.append(rf_result)
    roc_probs[rf_result.model_name] = rf_prob
    plot_roc_curve(y_test.to_numpy(), rf_prob, rf_result.model_name, "roc_random_forest.png")

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb_result, xgb_model, xgb_prob = fit_sklearn_model(
        model_name="LightGBM",
        estimator=LGBMClassifier(
            objective="binary",
            random_state=RANDOM_STATE,
            n_jobs=1,
            class_weight="balanced",
            verbosity=-1,
        ),
        param_grid={
            "model__n_estimators": [50, 100],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        },
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        save_name="lightgbm",
    )
    results.append(xgb_result)
    roc_probs[xgb_result.model_name] = xgb_prob
    plot_roc_curve(y_test.to_numpy(), xgb_prob, xgb_result.model_name, "roc_lightgbm.png")

    mlp_result, mlp_prob = train_mlp(X_train, y_train, X_test, y_test)
    results.append(mlp_result)
    roc_probs[mlp_result.model_name] = mlp_prob
    plot_roc_curve(y_test.to_numpy(), mlp_prob, mlp_result.model_name, "roc_mlp.png")

    summary_rows = []
    hyperparams = {}
    for r in results:
        row = {"Model": r.model_name}
        row.update(r.metrics)
        summary_rows.append(row)
        hyperparams[r.model_name] = r.best_params

    summary_df = pd.DataFrame(summary_rows).sort_values(by="F1", ascending=False)
    summary_df.to_csv(DATA_DIR / "model_comparison.csv", index=False)

    with open(DATA_DIR / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=2)

    plt.figure(figsize=(8, 4))
    sns.barplot(data=summary_df, x="Model", y="F1", hue="Model", legend=False, palette="viridis")
    plt.title("Model Comparison by F1 Score")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_f1_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    for model_name, prob in roc_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - All Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_all_models.png", dpi=150)
    plt.close()

    best_tree = max([rf_result, xgb_result], key=lambda r: r.metrics["F1"])
    best_tree_name = best_tree.model_name
    tree_pipeline = rf_model if best_tree_name == "Random Forest" else xgb_model
    run_shap(best_tree_name, X_train, X_test, tree_pipeline)

    captions["model_f1_comparison.png"] = (
        "The F1 comparison highlights the best balance between precision and recall for large-fire detection. "
        "Tree ensembles generally outperform linear baselines due to nonlinear interactions in geospatial and cause features."
    )
    captions["roc_all_models.png"] = (
        "ROC curves show discrimination quality across all thresholds, with larger AUC indicating stronger ranking ability. "
        "The top-performing ensemble model is selected for explainability and decision-support insights."
    )
    captions["shap_summary_beeswarm.png"] = (
        "The SHAP beeswarm plot shows both global feature importance and direction: positive SHAP values increase predicted large-fire risk. "
        "This helps identify which operational and environmental factors push events into higher-risk territory."
    )
    captions["shap_summary_bar.png"] = (
        "The mean absolute SHAP bar chart ranks the strongest drivers of the model's predictions. "
        "These ranked factors provide a practical shortlist for monitoring and policy prioritization."
    )
    captions["shap_waterfall_example.png"] = (
        "The waterfall view decomposes a single prediction into feature-level contributions, from base rate to final probability. "
        "This supports transparent, case-by-case explanation for stakeholders and incident planners."
    )

    with open(DATA_DIR / "plot_captions.json", "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2)

    with open(DATA_DIR / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_overall_model": summary_df.iloc[0]["Model"],
                "best_tree_model": best_tree_name,
                "target_positive_rate": float(y.mean()),
                "train_rows": int(X_train.shape[0]),
                "test_rows": int(X_test.shape[0]),
            },
            f,
            indent=2,
        )

    print("Training complete. Artifacts saved to:", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
