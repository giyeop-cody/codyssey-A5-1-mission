"""신용 점수 회귀(미션 요구 4-회귀) — Ridge/Lasso α 스윕 {0.01, 0.1, 1, 10, 100}.

계수는 표준화 공간에서 읽는다(스케일러가 Pipeline 안 → fit 은 train 만).
스윕 산출물: α 별 계수 6개·test RMSE (Ridge/Lasso) + Ridge(1.0) 의 RMSE/MAE/R²
+ Lasso α=100 '계수 전부 0' 확인(게이트 G4 — 규제가 모델을 죽이는 지점을 숨기지 않는다).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline

from config import ALPHA_GRID, FEATURES
from src._common import reg_metrics, reg_split
from src.features import build_preprocessor


def _coef_dict(pipe: Pipeline) -> dict:
    return {f: float(c) for f, c in zip(FEATURES, pipe.named_steps["model"].coef_)}


def sweep(df) -> dict:
    """probe E3 과 같은 규약: 무계층 8:2(rs=42), 표준화 계수, test RMSE."""
    Xtr, Xte, ytr, yte = reg_split(df)

    rows = []
    for alpha in ALPHA_GRID:
        ridge = Pipeline(
            [
                ("prep", build_preprocessor(FEATURES)),
                ("model", Ridge(alpha=alpha)),
            ]
        ).fit(Xtr, ytr)
        lasso = Pipeline(
            [
                ("prep", build_preprocessor(FEATURES)),
                ("model", Lasso(alpha=alpha, max_iter=20000)),
            ]
        ).fit(Xtr, ytr)

        pr = ridge.predict(Xte)
        pl = lasso.predict(Xte)
        rows.append(
            {
                "alpha": alpha,
                "Ridge_계수": _coef_dict(ridge),
                "Lasso_계수": _coef_dict(lasso),
                "Ridge_RMSE": float(np.sqrt(np.mean((yte - pr) ** 2))),
                "Lasso_RMSE": float(np.sqrt(np.mean((yte - pl) ** 2))),
            }
        )

    ridge10 = Pipeline(
        [("prep", build_preprocessor(FEATURES)), ("model", Ridge(alpha=1.0))]
    ).fit(Xtr, ytr)
    lasso_best = Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            ("model", Lasso(alpha=0.01, max_iter=20000)),
        ]
    ).fit(Xtr, ytr)

    # 미션 최종결과물 2의 '출력: 0~1000 범위의 신용 점수 예측값' — 범위 준수를 실측으로 보인다
    pred10 = ridge10.predict(Xte)
    pred_samples = [
        {
            "고객": int(i),
            "실측_점수": float(yte.loc[i]),
            "예측_점수": float(p),
        }
        for i, p in zip(list(Xte.index[:5]), pred10[:5])
    ]
    pred_range = {
        "min": float(pred10.min()),
        "max": float(pred10.max()),
        "범위_0_1000_준수": bool(pred10.min() >= 0 and pred10.max() <= 1000),
    }

    row100 = rows[-1]
    lasso100_maxabs = max(abs(v) for v in row100["Lasso_계수"].values())

    return {
        "분할": {
            "test_size": 0.2,
            "random_state": 42,
            "stratify": None,
            "train": int(len(Xtr)),
            "test": int(len(Xte)),
        },
        "알파그리드": ALPHA_GRID,
        "스윕": rows,
        "Ridge_1.0": {
            **reg_metrics(yte, ridge10.predict(Xte)),
            "계수": _coef_dict(ridge10),
            "예측값_범위": pred_range,
            "예측_샘플": pred_samples,
        },
        "Lasso_알파0.01": {
            **reg_metrics(yte, lasso_best.predict(Xte)),
            "계수": _coef_dict(lasso_best),
        },
        "Lasso_알파100": {
            "계수_전부0": bool(lasso100_maxabs == 0.0),
            "최대절대계수": float(lasso100_maxabs),
            "RMSE": row100["Lasso_RMSE"],
        },
        "노이즈_하한": {
            "시그마": 30.0,
            "설명": "생성식의 노이즈 N(0,30) — RMSE 의 이론 하한 근사. "
            "Ridge RMSE ≈ 29.4 는 '거의 최적'이지 '신호가 쉽다'가 아니다.",
        },
        "테스트_타깃": {
            "mean": float(np.mean(yte)),
            "std": float(np.std(yte)),
            "min": float(np.min(yte)),
            "max": float(np.max(yte)),
        },
    }
