from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from model.src.config import RAW_FRAUD_CSV, TARGET
from model.src.data.clean import clean
from model.src.data.encode import encode_transaction_type
from model.src.data.load import load_data
from model.src.data.split import Splits, load_splits, make_splits, save_splits
from model.src.evaluation.explain import gain_importance, shap_summary
from model.src.evaluation.metrics import Report, evaluate
from model.src.evaluation.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_pr_curves_combined,
    plot_roc_curve,
    plot_score_distribution,
)
from model.src.evaluation.report import comparison_table, save_metrics_json
from model.src.features.preprocess import fit_preprocessor, split_xy, transform
from model.src.training.model import fit_supervised, fit_logistic_regression, fit_random_forest
from model.src.training.model_io import save


DEFAULT_THRESHOLDS = {"xgb": 0.43, "rf": 0.5, "lr": 0.5}


@dataclass
class TrainedArtifacts:
    preprocessor: Any
    model: Any
    threshold: Any  # dict[str, float] keyed by model name; legacy artifacts may carry a float
    feature_names: list[str]
    models: dict[str, Any] = None

    def threshold_for(self, name: str) -> float:
        if isinstance(self.threshold, dict):
            return float(self.threshold.get(name, 0.5))
        return float(self.threshold)


def prepare() -> Splits:
    df = load_data(RAW_FRAUD_CSV)
    df = clean(df)
    df = encode_transaction_type(df)
    splits = make_splits(df)
    save_splits(splits)
    print(
        f"splits: test={len(splits.test):,} val={len(splits.val):,} "
        f"labeled={len(splits.labeled_train):,} unlabeled={len(splits.unlabeled_train):,}"
    )
    print(f"val fraud rate:  {splits.val[TARGET].mean():.5f}")
    print(f"test fraud rate: {splits.test[TARGET].mean():.5f}")
    return splits


def train(splits: Splits | None = None) -> TrainedArtifacts:
    splits = splits or load_splits()

    pre = fit_preprocessor(splits.labeled_train, splits.unlabeled_train)
    _, y_lab = split_xy(splits.labeled_train)

    X_lab = transform(pre, splits.labeled_train)

    print("Training Supervised XGBoost model...")
    xgb_model = fit_supervised(X_lab, y_lab)

    print("Training Supervised Logistic Regression model...")
    lr_model = fit_logistic_regression(X_lab, y_lab)

    print("Training Supervised Random Forest model...")
    rf_model = fit_random_forest(X_lab, y_lab)

    models = {
        "xgb": xgb_model,
        "lr": lr_model,
        "rf": rf_model,
    }

    try:
        high_amount_threshold = float(splits.labeled_train["amount"].quantile(0.99))
        save(high_amount_threshold, "high_amount_threshold.joblib")
        print(f"Saved high_amount_threshold: {high_amount_threshold}")
    except Exception as e:
        print(f"Could not save high_amount_threshold: {e}")

    art = TrainedArtifacts(
        preprocessor=pre,
        model=xgb_model,
        threshold=dict(DEFAULT_THRESHOLDS),
        feature_names=list(X_lab.columns),
        models=models,
    )
    save(art, "model.joblib")
    return art


def evaluate_all(art: TrainedArtifacts, splits: Splits | None = None) -> dict[str, Report]:
    splits = splits or load_splits()
    _, y_test = split_xy(splits.test)

    X_test = transform(art.preprocessor, splits.test)

    models_dict = art.models if getattr(art, "models", None) is not None else {"xgb": art.model}

    reports = {}
    scored = {}
    for name, model in models_dict.items():
        thr = art.threshold_for(name)
        print(f"Evaluating {name} @ threshold={thr}...")
        scores = model.predict_proba(X_test)[:, 1]
        reports[name] = evaluate(y_test, scores, threshold=thr)
        scored[name] = (np.asarray(y_test), scores)

        plot_confusion_matrix(y_test, scores, thr, name)
        plot_pr_curve(y_test, scores, name)
        plot_roc_curve(y_test, scores, name)
        plot_score_distribution(y_test, scores, name)
        plot_feature_importance(model, art.feature_names, name)

    plot_pr_curves_combined(scored)

    table = comparison_table(reports)
    print("\nModel Comparison Table:")
    print(table.to_string(index=False))

    save_metrics_json(reports)

    try:
        shap_summary(art.model, X_test)
    except Exception as e:
        print(f"shap failed ({e}); writing gain-based importance instead")

    if hasattr(art.model, "get_booster"):
        try:
            gi = gain_importance(art.model, art.feature_names)
            print("\nTop features by gain (XGBoost):")
            print(gi.head(10).to_string())
        except Exception as e:
            print(f"gain importance failed ({e})")

    return reports


def run_all() -> dict[str, Report]:
    splits = prepare()
    art = train(splits)
    return evaluate_all(art, splits)
