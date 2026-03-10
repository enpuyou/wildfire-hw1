# Final Writeup

## Executive Summary

This project uses the Fire Program Analysis Fire-Occurrence Database (FPA FOD) to predict whether a wildfire event becomes a large fire. The modeling target is `IS_LARGE_FIRE`, defined as 1 when `FIRE_SIZE_CLASS` is D, E, F, or G, and 0 otherwise. For computational practicality while preserving statistical power, the analysis uses a random 20,000-row sample from the SQLite source, with a held-out 30% test set and `random_state=42` throughout reproducible splitting and model configuration.

This prediction problem is operationally important because large fires create disproportionate public-safety, ecological, and economic harm relative to smaller incidents. A model that identifies higher-risk events early can improve pre-positioning of crews, prioritization of suppression resources, and communication of incident risk to decision-makers.

The final workflow covers end-to-end descriptive analytics, predictive modeling, explainability, and deployment in Streamlit. On this run, the positive class rate is 2.805% (highly imbalanced), so model quality is judged primarily by F1 and AUC-ROC rather than accuracy alone.

## Predictive Modeling Results and Interpretation

### Model Comparison (Test Set)

- LightGBM: Accuracy 0.8083, Precision 0.0708, Recall 0.4821, F1 0.1235, AUC 0.7329
- Random Forest: Accuracy 0.7827, Precision 0.0684, Recall 0.5357, F1 0.1213, AUC 0.7608
- Logistic Regression (baseline): Accuracy 0.6613, Precision 0.0570, Recall 0.7143, F1 0.1056, AUC 0.7520
- Decision Tree: Accuracy 0.7505, Precision 0.0573, Recall 0.5119, F1 0.1031, AUC 0.6627
- Neural Network (MLP): Accuracy 0.9720, Precision 0.0000, Recall 0.0000, F1 0.0000, AUC 0.7288

### Best Model and Hyperparameters

By F1 (the key metric for this imbalanced classification setting), LightGBM is the best-performing model with F1 = 0.1235. Best LightGBM settings from 5-fold GridSearchCV are: `n_estimators=100`, `max_depth=5`, and `learning_rate=0.1`.

Interpretation: ensemble tree methods provide the best precision-recall balance on this feature set, while logistic regression remains competitive in recall but has weaker precision. The neural network reaches high accuracy but fails to recover positives at threshold 0.5 in this run, highlighting how accuracy can be misleading under severe imbalance.

### Trade-offs

- If the objective is to minimize missed large fires, logistic regression offers the highest recall (0.7143) but at low precision.
- If the objective is a better precision-recall compromise, LightGBM gives the best F1 and should be preferred.
- Random Forest has the highest AUC (0.7608), meaning strongest ranking discrimination, but a slightly weaker F1 than LightGBM at the chosen threshold.

## Explainability (SHAP) Interpretation

SHAP was run using the best tree model (LightGBM). The top global drivers by mean absolute SHAP are:

1. numeric__LONGITUDE (|SHAP| = 0.8456, average direction: decreases risk)
2. numeric__LATITUDE (|SHAP| = 0.2847, average direction: decreases risk)
3. numeric__DISCOVERY_DOY (|SHAP| = 0.2064, average direction: decreases risk)
4. numeric__DISCOVERY_HOUR (|SHAP| = 0.1929, average direction: increases risk)
5. categorical__STAT_CAUSE_DESCR_Debris Burning (|SHAP| = 0.1645, average direction: decreases risk)

Additional influential features include FIRE_YEAR, Miscellaneous cause category, STATE_NC, Lightning cause, and Arson cause. The SHAP waterfall example selected a high-risk case with predicted probability 0.9576, showing how individual feature contributions add from baseline risk to a high final risk estimate.

Operationally, these results suggest that geospatial coordinates and seasonal/timing context are dominant predictors in this sample, with ignition cause categories adding meaningful incremental signal.

### Current limitations

- The modeling uses a sampled subset (20,000 rows), so performance may shift when trained on larger slices or full data.
- Very low prevalence (2.8% positives) keeps precision low for all models; this is expected but limits direct operational precision.
- The neural network underperformed badly at default threshold, suggesting a need for threshold tuning, class weighting, focal loss, or resampling.
- Features are intentionally compact (8 predictors + engineered hour), so additional weather/fuel/topography context could improve practical signal.

### Overall assessment

This is a solid and meaningful baseline-to-deployment analysis with conclusions that are useful for stakeholder communication, but not yet production-grade for high-stakes suppression decisions without further threshold calibration, richer features, and external validation.
