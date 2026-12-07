"""Train, tune, compare, evaluate and register the selected SLA classifier."""
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
)

from .features import RAW_FEATURES, ALL_FEATURES, create_features
from .splitting import split_one_version

ROOT = Path(__file__).resolve().parents[1]
TARGET = "sla_breach"
TRACKING_DIR = ROOT / "mlruns"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FEATURE_DIR = ROOT / "data" / "feature_store"

def load_splits():
    splits = {}
    for version in ("V1", "V2"):
        paths = ROOT / "data" / "processed" / version
        if not (paths / "train.csv").exists():
            split_one_version(version)
        splits[version] = {
            part: pd.read_csv(paths / f"{part}.csv")
            for part in ("train", "validation", "test")
        }
    return splits

def prepare_xy(frame: pd.DataFrame, feature_columns):
    featured = create_features(frame)
    X = featured[feature_columns].copy()
    y = featured[TARGET].astype(int)
    return X, y

def make_pipeline(estimator, feature_columns):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocess = ColumnTransformer(
        [("numeric", numeric, feature_columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocessing", preprocess), ("model", estimator)])

def score_model(model, X, y):
    predictions = model.predict(X)
    return {
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y, predictions)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }

def log_run(name, version_label, feature_set, params, metrics, model):
    with mlflow.start_run(run_name=name):
        mlflow.log_param("data_versions", version_label)
        mlflow.log_param("feature_set", feature_set)
        mlflow.log_param("feature_count", len(feature_set.split(",")))
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "confusion_matrix"})
        mlflow.log_dict({"confusion_matrix": metrics["confusion_matrix"]}, "confusion_matrix.json")
        mlflow.sklearn.log_model(model, artifact_path="model")

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment("Payment_Gateway_SLA_Set11")

    splits = load_splits()

    # Persist a reusable feature-store file for every split/version.
    for version, parts in splits.items():
        for part, df in parts.items():
            create_features(df).to_csv(
                FEATURE_DIR / f"{version}_{part}_features.csv", index=False
            )

    train_all = pd.concat([splits[v]["train"] for v in splits], ignore_index=True)
    val_all = pd.concat([splits[v]["validation"] for v in splits], ignore_index=True)

    feature_sets = {
        "raw_8": RAW_FEATURES,
        "raw_plus_engineered_11": ALL_FEATURES,
    }

    candidates = []
    validation_experiments = []

    for feature_name, feature_columns in feature_sets.items():
        X_train, y_train = prepare_xy(train_all, feature_columns)
        X_val, y_val = prepare_xy(val_all, feature_columns)

        # Logistic Regression baseline
        lr = make_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=21),
            feature_columns,
        )
        lr.fit(X_train, y_train)
        lr_metrics = score_model(lr, X_val, y_val)
        log_run(
            f"{feature_name}_LogisticRegression", "V1+V2", feature_name,
            {"max_iter": 2000, "class_weight": "balanced"}, lr_metrics, lr
        )
        validation_experiments.append({
            "feature_set": feature_name, "model": "LogisticRegression",
            **lr_metrics,
        })
        candidates.append((feature_name, "LogisticRegression", lr, lr_metrics))

        # Tuned Random Forest
        rf_pipe = make_pipeline(
            RandomForestClassifier(
                random_state=21, class_weight="balanced", n_jobs=-1
            ), feature_columns
        )
        search = GridSearchCV(
            rf_pipe,
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [None, 10],
                "model__min_samples_leaf": [1, 3],
            },
            scoring="f1_macro",
            cv=3,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        rf = search.best_estimator_
        rf_metrics = score_model(rf, X_val, y_val)
        log_run(
            f"{feature_name}_TunedRandomForest", "V1+V2", feature_name,
            search.best_params_, rf_metrics, rf
        )
        validation_experiments.append({
            "feature_set": feature_name, "model": "TunedRandomForest",
            "best_params": search.best_params_, **rf_metrics,
        })
        candidates.append((feature_name, "TunedRandomForest", rf, rf_metrics))

        # Third distinct algorithm
        gb = make_pipeline(
            HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.08, random_state=21
            ), feature_columns
        )
        gb.fit(X_train, y_train)
        gb_metrics = score_model(gb, X_val, y_val)
        log_run(
            f"{feature_name}_HistGradientBoosting", "V1+V2", feature_name,
            {"max_iter": 150, "learning_rate": 0.08}, gb_metrics, gb
        )
        validation_experiments.append({
            "feature_set": feature_name, "model": "HistGradientBoosting",
            **gb_metrics,
        })
        candidates.append((feature_name, "HistGradientBoosting", gb, gb_metrics))

    # Select strictly on pooled validation macro F1; test data has not been used.
    selected = max(candidates, key=lambda item: item[3]["macro_f1"])
    selected_feature_name, selected_name, selected_model, selected_val_metrics = selected
    selected_features = feature_sets[selected_feature_name]

    # Locked test evaluation, separately for V1, V2 and pooled test.
    test_frames = {v: splits[v]["test"] for v in ("V1", "V2")}
    test_frames["POOLED"] = pd.concat(list(test_frames.values()), ignore_index=True)
    selected_test = {}
    baseline_test = {}

    # Baseline is always the raw-eight-feature Logistic Regression model.
    baseline = make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=21),
        RAW_FEATURES,
    )
    baseline.fit(*prepare_xy(train_all, RAW_FEATURES))

    for version, frame in test_frames.items():
        X_sel, y = prepare_xy(frame, selected_features)
        selected_test[version] = score_model(selected_model, X_sel, y)
        X_base, y_base = prepare_xy(frame, RAW_FEATURES)
        baseline_test[version] = score_model(baseline, X_base, y_base)

    # Freeze the exact fitted preprocessing + estimator pipeline for serving.
    joblib.dump(selected_model, MODEL_DIR / "best_model.joblib")
    metadata = {
        "model_name": selected_name,
        "feature_set": selected_feature_name,
        "feature_columns": selected_features,
        "validation_macro_f1": selected_val_metrics["macro_f1"],
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    results = {
        "data_versions": {"V1": 800, "V2": 400},
        "split_seed": 21,
        "validation_experiments": validation_experiments,
        "selected_model": metadata,
        "selected_validation_metrics": selected_val_metrics,
        "selected_test_metrics": selected_test,
        "logistic_regression_baseline_test_metrics": baseline_test,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    # Register the chosen fitted pipeline. A local file-based MLflow store is used.
    with mlflow.start_run(run_name="Final_Selected_Registered_Model"):
        mlflow.log_param("selected_model", selected_name)
        mlflow.log_param("selected_feature_set", selected_feature_name)
        mlflow.log_metric("validation_macro_f1", selected_val_metrics["macro_f1"])
        mlflow.sklearn.log_model(
            selected_model,
            artifact_path="selected_model",
            registered_model_name="PaymentSLAClassifier",
        )

    print(json.dumps(results, indent=2))
    print(f"Selected: {selected_name} / {selected_feature_name}")

if __name__ == "__main__":
    main()
