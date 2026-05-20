from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier

from model.src.config import XGB_PARAMS


def class_weight(y: pd.Series | np.ndarray) -> float:
    # scale_pos_weight = N_negative / N_positive.
    y = np.asarray(y)
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    return neg / pos


def fit_supervised(X: pd.DataFrame, y: pd.Series, **overrides) -> XGBClassifier:
    params = {**XGB_PARAMS, "scale_pos_weight": class_weight(y), **overrides}
    model = XGBClassifier(**params)
    model.fit(X, y)
    return model


def fit_logistic_regression(X: pd.DataFrame, y: pd.Series, **overrides) -> LogisticRegression:
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=44, **overrides)
    model.fit(X, y)
    return model


def fit_random_forest(X: pd.DataFrame, y: pd.Series, **overrides) -> RandomForestClassifier:
    model = RandomForestClassifier(class_weight="balanced", random_state=44, n_jobs=-1, **overrides)
    model.fit(X, y)
    return model


def fit_self_training(X_labeled: pd.DataFrame, y_labeled: pd.Series, X_unlabeled: pd.DataFrame, **overrides) -> SelfTrainingClassifier:
    sample_size = min(10000, len(X_unlabeled))
    X_unlabeled_sampled = X_unlabeled.sample(n=sample_size, random_state=44)
    
    X_combined = pd.concat([X_labeled, X_unlabeled_sampled], axis=0, ignore_index=True)
    y_unlabeled = pd.Series([-1] * len(X_unlabeled_sampled))
    y_combined = pd.concat([y_labeled, y_unlabeled], axis=0, ignore_index=True)
    
    base_est = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=44)
    model = SelfTrainingClassifier(estimator=base_est, threshold=0.75, **overrides)
    model.fit(X_combined, y_combined)
    return model

