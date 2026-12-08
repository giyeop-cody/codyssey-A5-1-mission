"""공정 비교 — 같은 6피처·같은 test 2,000 에서 규칙(fair_rules) vs LR vs RF.

RF 임계값은 test 를 보지 않고 train 8,000 의 stratified 5-fold OOF F1 로만 고른다.
결과: reports/fair-comparison.json (scripts/run_all.py 가 생성).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from config import FEATURES, SEED
from src._common import clf_metrics, clf_split
from src.fair_rules import THRESHOLD, score
from src.features import build_preprocessor


def run(df, best_params: dict) -> dict:
    Xtr, Xte, ytr, yte = clf_split(df)
    model = Pipeline([
        ("prep", build_preprocessor(FEATURES)),
        ("model", RandomForestClassifier(random_state=SEED, n_jobs=1, **best_params)),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    ts = np.linspace(0.05, 0.95, 19)
    f1s = [f1_score(ytr, oof >= t) for t in ts]
    threshold = float(ts[int(np.argmax(f1s))])

    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    rules = score(Xte)
    return {
        "features": FEATURES,
        "train_n": len(Xtr),
        "test_n": len(Xte),
        "threshold_selection": "train-only stratified 5-fold OOF F1; test never used",
        "rf_threshold": threshold,
        "rf_oof_f1": float(max(f1s)),
        "same_features_rule": clf_metrics(yte, rules >= THRESHOLD, rules),
        "rf_default": clf_metrics(yte, prob >= 0.5, prob),
        "rf_oof_threshold": clf_metrics(yte, prob >= threshold, prob),
        "interpretation": "Threshold changes F1/recall tradeoff, not AUC; cannot guarantee all metrics improve.",
    }
