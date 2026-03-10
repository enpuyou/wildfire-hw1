# Wildfire HW1 — End-to-End Data Science Workflow

This project completes the MSIS 522 HW1 requirements using the Kaggle FPA FOD wildfire SQLite dataset (`FPA_FOD_20170508.sqlite`).

## Project Scope

- **Task type:** Binary classification
- **Target:** `IS_LARGE_FIRE` (1 if `FIRE_SIZE_CLASS` in D/E/F/G, else 0)
- **Models implemented:**
  - Logistic Regression (baseline)
  - Decision Tree (GridSearchCV, 5-fold)
  - Random Forest (GridSearchCV, 5-fold)
  - LightGBM (GridSearchCV, 5-fold)
  - Neural Network (PyTorch MLP, 2 hidden layers)
- **Explainability:** SHAP summary, SHAP bar, SHAP waterfall
- **Deployment:** Streamlit app with all required tabs and interactive prediction

## Repository Structure

- `src/wildfire_hw1/train.py` — full pipeline (EDA, modeling, explainability, artifact generation)
- `app.py` — Streamlit app
- `artifacts/` — generated plots, models, and metadata (created after training)
- `requirements.txt` — reproducible package list
- `pyproject.toml` — Poetry project configuration

## Environment Setup (Poetry)

```bash
poetry install
```

If Poetry is not installed:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

## Run Training Pipeline

```bash
poetry run python -m wildfire_hw1.train
```

This command:
- loads a random sample from SQLite (partial dataset for practicality)
- creates all descriptive plots
- trains and evaluates all required models
- saves model artifacts, hyperparameters, and metrics
- generates SHAP explainability plots

## Run Streamlit App

```bash
poetry run streamlit run app.py
```

## Streamlit Deployment

Deploy to Streamlit Community Cloud:
1. Push this repository to GitHub.
2. In Streamlit Cloud, create a new app from this repo.
3. Set app entrypoint to `app.py`.
4. Ensure generated `artifacts/` are available in repo or generated before deployment.

## Notes

- Randomness uses `random_state=42` across split/model settings where applicable.
- Evaluation metrics: Accuracy, Precision, Recall, F1, AUC-ROC.
- Held-out test set: 30%.
