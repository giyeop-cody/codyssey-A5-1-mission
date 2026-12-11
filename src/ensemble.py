"""앙상블(미션 요구 4-앙상블) — RandomForest + GridSearchCV(12조합 ≤ 100) + 특징중요도.

프로토콜이 두 개다(스터디로그 probe E5 와의 정합성 + 올바른 평가를 위해):

  B(채택·README 표): GridSearchCV 를 **train(8,000) 에만** 뿌리고 5-fold.
     하이퍼파라미터 '탐색'이 test 를 보면 test AUC 가 낙관 편향된다 — 미션의
     누수 방지 원칙(요구 3)은 모델 선택 단계에도 동일하게 적용된다.
  A(재현·기록): probe E5 프로토콜 그대로 — 전체(10,000)에서 cv=3 탐색 후 train 재적합.
     스터디로그 학습맵의 근거 숫자(CV 0.9475 / test 0.9418)와 같은 프로토콜로 재현해
     두 프로토콜의 차이를 숫자로 남긴다. README 표에는 B 를 쓴다.

특징중요도 + 학습곡선(보너스 3)도 여기서 잰다.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import FEATURES, FOLDS, LC_SIZES, LR_MAX_ITER, RF_PARAM_GRID, SEED, TREE_PARAM_GRID
from src._common import clf_metrics, clf_split
from src.features import build_preprocessor


def _importance(rf, label) -> dict:
    return {
        "모델": label,
        "순위": [
            {"feature": f, "importance": float(v)}
            for f, v in sorted(
                zip(FEATURES, rf.feature_importances_),
                key=lambda kv: -kv[1],
            )
        ],
    }


def run(df) -> dict:
    Xtr, Xte, ytr, yte = clf_split(df)

    # ── 프로토콜 B(채택): train 만 탐색, 5-fold ─────────────────────────────
    pipe_b = Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            (
                "model",
                RandomForestClassifier(random_state=SEED, n_jobs=1),
            ),
        ]
    )
    grid_b = {f"model__{k}": v for k, v in RF_PARAM_GRID.items()}
    gs_b = GridSearchCV(
        pipe_b,
        grid_b,
        cv=StratifiedKFold(n_splits=FOLDS),
        scoring="roc_auc",
        n_jobs=1,
    ).fit(Xtr, ytr)
    rf_b = gs_b.best_estimator_
    proba_b = rf_b.predict_proba(Xte)[:, 1]
    auc_b = float(roc_auc_score(yte, proba_b))
    # 비교표(원문 최종결과물 1)에 RF 행의 Acc·Prec·Rec·F1 까지 채운다(10-10 리스크 해소)
    met_b = clf_metrics(yte, rf_b.predict(Xte))

    # ── 프로토콜 A(재현): probe E5 그대로 — 전체 데이터 탐색(cv=3) 후 train 재적합 ──
    Xs_full = StandardScaler().fit_transform(df[FEATURES])  # probe 코드 경로 보존
    gs_a = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        RF_PARAM_GRID,
        cv=3,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(Xs_full, df["is_overdue"])
    sc_tr = StandardScaler().fit(Xtr)
    rf_a = RandomForestClassifier(random_state=SEED, n_jobs=1, **gs_a.best_params_).fit(
        sc_tr.transform(Xtr), ytr
    )
    proba_a = rf_a.predict_proba(sc_tr.transform(Xte))[:, 1]
    auc_a = float(roc_auc_score(yte, proba_a))

    # ── 특징중요도(B 채택 모델) ─────────────────────────────────────────────
    imp_b = _importance(rf_b.named_steps["model"], "RF(GridSearch·train만탐색)")
    imp_a = _importance(rf_a, "RF(probe 프로토콜 재현)")

    top3_b = [r["feature"] for r in imp_b["순위"][:3]]
    해석3줄 = [
        f"상위 3개({', '.join(top3_b)})는 라벨 생성식의 3개 항(income/100×3, overdue×50, debt×100)과 "
        "그대로 대응한다 — 모델이 '발견'한 게 아니라 생성 규칙을 '복원'한 것이다.",
        "생성식에 없는 spending_score·age·credit_card_count 는 중요도가 크게 낮다(노이즈 항) — "
        "트리가 노이즈를 신호로 착각하지 않았다는 뜻에서만 의미가 있다.",
        "따라서 AUC 0.95는 예측력이 아니라 '라벨이 소득을 본다'(r=0.728)는 생성 구조의 역산 성공이다. "
        "역산≠예측: 실데이터에서 이 숫자가 나오면 오히려 누수를 의심해야 한다.",
    ]

    # ── 학습곡선(보너스 3) — 편향·분산 트레이드오프 시각화 ───────────────────
    lc = {}
    for tag, est in (
        (
            "LR_balanced",
            Pipeline(
                [
                    ("prep", build_preprocessor(FEATURES)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=LR_MAX_ITER, class_weight="balanced"
                        ),
                    ),
                ]
            ),
        ),
        ("RF_best", rf_b),
    ):
        sizes, tr_s, val_s = learning_curve(
            est,
            Xtr,
            ytr,
            train_sizes=LC_SIZES,
            cv=StratifiedKFold(n_splits=FOLDS),
            scoring="roc_auc",
            n_jobs=1,
        )
        lc[tag] = {
            "sizes": [int(s) for s in sizes],
            "train": [float(v) for v in tr_s.mean(1)],
            "valid": [float(v) for v in val_s.mean(1)],
        }
    for tag, d in lc.items():
        d["갭_마지막"] = round(d["train"][-1] - d["valid"][-1], 4)

    # ── 단일 트리 비교군(평가 Q1-6 '단일 모델 대비 향상' 판정) — 프로토콜 B 와 같은 규약 ──
    pipe_t = Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            ("model", DecisionTreeClassifier(random_state=SEED)),
        ]
    )
    gs_t = GridSearchCV(
        pipe_t,
        {f"model__{k}": v for k, v in TREE_PARAM_GRID.items()},
        cv=StratifiedKFold(n_splits=FOLDS),
        scoring="roc_auc",
        n_jobs=1,
    ).fit(Xtr, ytr)
    pt = gs_t.best_estimator_
    proba_t = pt.predict_proba(Xte)[:, 1]
    met_t = clf_metrics(yte, pt.predict(Xte))
    met_t["auc"] = float(roc_auc_score(yte, proba_t))
    tree_cmp = {
        "모델": "DecisionTreeClassifier (단일 트리·GridSearch·train만 탐색·5-fold)",
        "조합수": int(np.prod([len(v) for v in TREE_PARAM_GRID.values()])),
        "CV_best_AUC": float(gs_t.best_score_),
        "best_params": {k.replace("model__", ""): v for k, v in gs_t.best_params_.items()},
        "test_AUC": met_t["auc"],
        "test_metrics": met_t,
    }

    fpr_b, tpr_b, _ = roc_curve(yte, proba_b)

    return {
        "탐색": {
            "모델": "RandomForestClassifier",
            "조합수": int(np.prod([len(v) for v in RF_PARAM_GRID.values()])),
            "제한": "미션 권고: 파라미터당 ≤5개 · 총 ≤100조합",
            "param_grid": RF_PARAM_GRID,
            "scoring": "roc_auc",
        },
        "프로토콜B_train만_cv5_채택": {
            "CV_best_AUC": float(gs_b.best_score_),
            "best_params": {k.replace("model__", ""): v for k, v in gs_b.best_params_.items()},
            "test_AUC": auc_b,
            "test_metrics": met_b,
            "CV_test_격차": round(float(gs_b.best_score_) - auc_b, 4),
            "importance": imp_b,
        },
        "프로토콜A_재현_전체데이터_cv3": {
            "CV_best_AUC": float(gs_a.best_score_),
            "best_params": {k: v for k, v in gs_a.best_params_.items()},
            "test_AUC": auc_a,
            "importance": imp_a,
            "비고": "studylog probe E5 프로토콜 재현 — 탐색에 전체 데이터(test 포함)를 썼으므로 "
            "test_AUC 가 경미하게 낙관 편향. 학습맵 근거숫자(0.9475/0.9418)와의 정합 확인용.",
        },
        "단일트리_비교_train만_cv5": tree_cmp,
        "importance_해석3줄": 해석3줄,
        "학습곡선": lc,
        "_roc_rf": (fpr_b.tolist(), tpr_b.tolist(), auc_b),
    }
