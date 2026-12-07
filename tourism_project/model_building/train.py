# train.py
# Step 3 of the pipeline: tune several classifiers, track everything with MLflow,
# pick the best model, choose a decision threshold and save the model into the backend
# deployment folder (it is baked into the backend Docker image, as in SuperKart).
import json
import os
import shutil
import warnings
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "model_building" / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
BACKEND_DIR = PROJECT_DIR / "deployment" / "backend"      # the Flask API loads the model from here
BACKEND_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = "best_tourism_model_v1.joblib"
CONFIG_FILE = "model_config.json"
RANDOM_STATE = 42

NUMERIC = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
           "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
           "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]
CATEGORICAL = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus"]

# ------------------------------------------------------------------ data + MLflow set-up
def read_split(name):
    return pd.read_csv(DATA_DIR / name)


tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
try:
    requests.get(tracking_uri, timeout=3)
except requests.exceptions.RequestException:
    tracking_uri = f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"        # stand-alone fallback
    print("MLflow server not reachable -> falling back to a local sqlite backend")
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("tourism-wellness-package")
print("MLflow tracking URI:", tracking_uri)

Xtrain, Xtest = read_split("Xtrain.csv"), read_split("Xtest.csv")
ytrain, ytest = read_split("ytrain.csv").squeeze(), read_split("ytest.csv").squeeze()
print("Train:", Xtrain.shape, "| Test:", Xtest.shape)

# ------------------------------------------------------------------ pre-processing + candidate models
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])

neg_pos_ratio = float((ytrain == 0).sum() / (ytrain == 1).sum())     # ~4.2 -> class imbalance handling
print(f"Class imbalance (negatives / positives): {neg_pos_ratio:.2f}")

candidates = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.1, 1, 10]}),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1),
        {"clf__n_estimators": [200], "clf__max_depth": [10, None],
         "clf__min_samples_leaf": [1, 2], "clf__max_features": ["sqrt", 0.5]}),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
         "clf__max_depth": [3, 5], "clf__subsample": [0.8]}),
    "XGBoost": (
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1),
        {"clf__n_estimators": [200, 300], "clf__learning_rate": [0.05, 0.1],
         "clf__max_depth": [3, 5, 7], "clf__colsample_bytree": [0.6, 0.8],
         "clf__scale_pos_weight": [1, neg_pos_ratio]}),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def evaluate(model, X, y, threshold=0.5, prefix=""):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {f"{prefix}accuracy": accuracy_score(y, pred), f"{prefix}precision": precision_score(y, pred, zero_division=0),
            f"{prefix}recall": recall_score(y, pred), f"{prefix}f1": f1_score(y, pred),
            f"{prefix}roc_auc": roc_auc_score(y, proba), f"{prefix}pr_auc": average_precision_score(y, proba)}


# ------------------------------------------------------------------ tuning with experiment tracking
results, fitted = [], {}
with mlflow.start_run(run_name="tourism-model-selection"):
    mlflow.log_params({"cv_folds": 5, "scoring": "f1", "n_train": len(Xtrain), "n_test": len(Xtest)})
    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        with mlflow.start_run(run_name=name, nested=True):
            search.fit(Xtrain, ytrain)
            best = search.best_estimator_
            train_m = evaluate(best, Xtrain, ytrain, prefix="train_")
            test_m = evaluate(best, Xtest, ytest, prefix="test_")
            mlflow.log_params({k.replace("clf__", ""): v for k, v in search.best_params_.items()})
            mlflow.log_metric("cv_f1", search.best_score_)
            mlflow.log_metrics({**train_m, **test_m})
            cv_path = ARTIFACT_DIR / f"cv_results_{name.replace(' ', '_')}.csv"
            pd.DataFrame(search.cv_results_).to_csv(cv_path, index=False)
            mlflow.log_artifact(str(cv_path))
        fitted[name] = best
        results.append({"Model": name, "CV F1": search.best_score_, **train_m, **test_m,
                        "Best params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()}})
        print(f"{name:<20} CV F1 = {search.best_score_:.4f} | test F1 = {test_m['test_f1']:.4f} "
              f"| test ROC-AUC = {test_m['test_roc_auc']:.4f}")

    results_df = pd.DataFrame(results).sort_values("CV F1", ascending=False).reset_index(drop=True)

    # ---- model selection uses the CROSS-VALIDATION score only (test set stays untouched)
    best_name = results_df.loc[0, "Model"]
    best_model = fitted[best_name]
    print(f"\nBest model (highest CV F1): {best_name}")

    # ---- decision threshold: maximise F1 on out-of-fold predictions of the training set
    oof = cross_val_predict(best_model, Xtrain, ytrain, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(ytrain, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    threshold = round(float(thr[int(np.argmax(f1s))]), 3)
    final_test = evaluate(best_model, Xtest, ytest, threshold=threshold, prefix="")
    print(f"Chosen classification threshold: {threshold}")
    print("Final test metrics @ threshold:", {k: round(v, 4) for k, v in final_test.items()})

    mlflow.log_param("best_model", best_name)
    mlflow.log_param("threshold", threshold)
    mlflow.log_metrics({f"final_test_{k}": v for k, v in final_test.items()})

    # ---- serialise model + configuration
    model_path, config_path = ARTIFACT_DIR / MODEL_FILE, ARTIFACT_DIR / CONFIG_FILE
    joblib.dump(best_model, model_path, compress=3)
    config = {"model_name": best_name, "threshold": threshold, "numeric_features": NUMERIC,
              "categorical_features": CATEGORICAL, "features": NUMERIC + CATEGORICAL,
              "test_metrics": {k: round(v, 4) for k, v in final_test.items()}}
    config_path.write_text(json.dumps(config, indent=2))
    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(config_path))

results_df.drop(columns=["Best params"]).round(4).to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
print("Artifacts saved in:", ARTIFACT_DIR)

# ------------------------------------------------------------------ ship the model with the backend
# Same idea as SuperKart: the serialized pipeline sits next to the Flask app and is copied into
# the backend Docker image, so the API needs no model registry and no network access at start-up.
for path in (model_path, config_path):
    shutil.copy(path, BACKEND_DIR / path.name)
print(f"Model + config copied to {BACKEND_DIR} "
      f"({(BACKEND_DIR / MODEL_FILE).stat().st_size / 1e6:.2f} MB)")
