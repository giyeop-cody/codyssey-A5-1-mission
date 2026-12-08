"""연체 위험 분류(미션 요구 4-분류) — LR 불균형 Ablation·혼동행렬·ROC·비용.

probe(experiments/probe_a5_1.py E1·E2·E4)와 같은 규약:
  - 분할: 8:2 stratified, random_state=42
  - LR: LogisticRegression(max_iter=3000), 전처리는 Pipeline(impute→scale)
  - AUC: predict_proba 의 양성 확률(양성=연체=1)

여기가 누수 규율(게이트 G2)과 비용 해석(게이트 G3)의 산출지다.
"""
from __future__ import annotations

import subprocess

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURES,
    FOLDS,
    LR_BALANCED_THRESHOLD,
    LR_MAX_ITER,
    SEED,
    TARGET_CLF,
    TEST_SIZE,
)
from src._common import ROOT, clf_metrics, clf_split
from src.features import build_preprocessor
from src import rules as rules_mod


def _lr_pipe(class_weight) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            (
                "clf",
                LogisticRegression(max_iter=LR_MAX_ITER, class_weight=class_weight),
            ),
        ]
    )


def run(df) -> dict:
    Xtr, Xte, ytr, yte = clf_split(df)
    y_all = df[TARGET_CLF]

    # ── LR Ablation: class_weight None vs balanced (G3) ─────────────────────
    out_lr = {}
    roc = {}
    proba_bal = None
    for tag, cw in (("class_weight_None", None), ("class_weight_balanced", "balanced")):
        pipe = _lr_pipe(cw).fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = pipe.predict(Xte)
        out_lr[tag] = clf_metrics(yte, pred, score=proba)
        fpr, tpr, _ = roc_curve(yte, proba)
        roc[tag] = (fpr.tolist(), tpr.tolist())
        if cw == "balanced":
            proba_bal = proba

    # 임계값 이동 0.5 → 0.30 (class_weight 와 같은 '다이얼'이 다른 축: 순위는 그대로, 판정만 이동)
    pred030 = (proba_bal >= LR_BALANCED_THRESHOLD).astype(int)
    out_lr["balanced_임계0.30"] = clf_metrics(yte, pred030)
    out_lr["AUC_불변_4자리"] = bool(
        round(out_lr["class_weight_None"]["auc"], 4)
        == round(out_lr["class_weight_balanced"]["auc"], 4)
    )

    # ── 하한 3종 + 전원 승인(다수클래스·전체 데이터) — G1 의 짝 ───────────────
    # 라벨 의미(2026-10-07 재검증 정정): y=1=연체 → 예측 1='연체 예측=거절', 예측 0='정상 예측=승인'.
    #   전원 승인 = 전부 0 예측(아무도 거절 안 함·다수클래스 전략) → acc 0.88
    #   전원 거절 = 전부 1 예측(모두 거절) → acc 0.12
    # 스터디로그 07 가이드 표에서 두 이름이 뒤바뀐 채 계승되어 있었음(숫자는 같고 라벨만 전도).
    n_te = len(yte)
    ones = np.ones(n_te, dtype=int)
    zeros = np.zeros(n_te, dtype=int)
    rng = np.random.default_rng(SEED)
    pred_rand = rng.integers(0, 2, size=n_te)
    score_rand = rng.uniform(size=n_te)

    lower = {
        "전원승인": clf_metrics(yte, zeros),
        "전원거절": clf_metrics(yte, ones),
        "무작위": clf_metrics(yte, pred_rand, score=score_rand),
    }
    # G1 은 '규칙(전체 10,000) vs 전원 승인(다수클래스·전체 10,000)' — 같은 모집단끼리 비교한다.
    lower_all = clf_metrics(y_all, np.zeros(len(y_all), dtype=int))

    # 연체 확률(0~1) 출력 샘플 — 미션 최종결과물 3의 '출력: 연체 확률 (0~1)' 을 눈에 보이게
    proba_sample = []
    for i, p in zip(list(Xte.index[:5]), proba_bal[:5]):
        proba_sample.append(
            {
                "고객": int(i),
                "age": int(df.loc[i, "age"]),
                "annual_income": float(df.loc[i, "annual_income"]),
                "debt_ratio": float(df.loc[i, "debt_ratio"]),
                "overdue_count_6m": int(df.loc[i, "overdue_count_6m"]),
                "연체확률": float(p),
                "판정(0.5)": "거절" if p >= 0.5 else "승인",
                "실제": "연체" if int(yte.loc[i]) == 1 else "정상",
            }
        )

    # ── 규칙 베이스라인(전체 = probe E1 규약) + test 버전(비교표용 동일 모집단) ─
    rule_full = rules_mod.rule_report(df, y_all)
    rule_test = clf_metrics(yte, rules_mod.rule_predict(df.loc[Xte.index]))
    rule_test["거절율"] = float(rules_mod.rule_predict(df.loc[Xte.index]).mean())
    rule_test["auc"] = float(roc_auc_score(yte, rules_mod.rule_score(df.loc[Xte.index])))
    sweep = rules_mod.sweep_thresholds(df, y_all)

    # ── 누수 실험(E4): 전체 fit 스케일러 vs train 만 fit ─────────────────────
    Xs = StandardScaler().fit_transform(df[FEATURES])  # 고의 누수: 전체에 fit
    Xtr2, Xte2, ytr2, yte2 = train_test_split(
        Xs, y_all, test_size=TEST_SIZE, random_state=SEED, stratify=y_all
    )
    leaky = LogisticRegression(
        max_iter=LR_MAX_ITER, class_weight="balanced"
    ).fit(Xtr2, ytr2)
    auc_leak = float(roc_auc_score(yte2, leaky.decision_function(Xte2)))
    auc_clean = out_lr["class_weight_balanced"]["auc"]
    분할_동일 = bool(np.array_equal(np.asarray(yte2), np.asarray(yte)))

    # ── 규율 assert 4종 (G2) — run_all 이 재는 값, tests/test_no_leak.py 가 산 채로 검사 ─
    disc = discipline(Xtr, ytr, df)

    # ── Pipeline 5-fold CV (G2) — 전체 데이터 위에서, 접기마다 prep 은 그 접기의 train 에만 fit ─
    cv_scores = cross_val_score(
        _lr_pipe("balanced"), df[FEATURES], y_all, cv=FOLDS, scoring="roc_auc"
    )
    cv = {
        "auc_mean": float(cv_scores.mean()),
        "auc_std": float(cv_scores.std()),
        "fold_별": [float(s) for s in cv_scores],
        "cv": FOLDS,
        "scoring": "roc_auc",
    }

    # ── 비용 해석 (G3) — FN(놓친 연체자) 1건 손실 L, FP(거절당한 건전 고객) 1건 기회손실 C ─
    fn_n = out_lr["class_weight_None"]["혼동"][2]
    fp_n = out_lr["class_weight_None"]["혼동"][1]
    fn_b = out_lr["class_weight_balanced"]["혼동"][2]
    fp_b = out_lr["class_weight_balanced"]["혼동"][1]
    d_fn, d_fp = fn_n - fn_b, fp_b - fp_n
    breakeven = d_fp / d_fn if d_fn else None
    scen = []
    for r in (1.0, 2.0, round(breakeven, 4), 3.0, 5.0, 10.0):
        c_none = r * fn_n + fp_n
        c_bal = r * fn_b + fp_b
        if abs(c_none - c_bal) < 0.5:
            verdict = "동일(손익분기)"
        elif c_none < c_bal:
            verdict = "None"
        else:
            verdict = "balanced"
        scen.append(
            {
                "L_over_C": r,
                "비용_None": round(c_none, 1),
                "비용_balanced": round(c_bal, 1),
                "더_저렴": verdict,
            }
        )

    return {
        "분할": {
            "방식": "train_test_split",
            "test_size": TEST_SIZE,
            "random_state": SEED,
            "stratify": TARGET_CLF,
            "train": int(len(Xtr)),
            "test": int(len(Xte)),
            "test_양성": int(np.asarray(yte).sum()),
        },
        "하한": lower,
        "전원승인_전체데이터": {"acc": lower_all["acc"], "모집단": "전체 10,000 (다수클래스=0예측)"},
        "예측확률_샘플": proba_sample,
        "규칙": {**rule_full, "test": rule_test, "스윕": sweep},
        "LR": out_lr,
        "비용": {
            "FN_None": fn_n,
            "FP_None": fp_n,
            "FN_balanced": fn_b,
            "FP_balanced": fp_b,
            "FN절감": d_fn,
            "FP증가": d_fp,
            "손익분기_L_over_C": breakeven,
            "역산식": "L/C = ΔFP/ΔFN — balanced 가 이기는 최소 손실비",
            "시나리오": scen,
        },
        "누수": {
            "leaky_AUC": auc_leak,
            "clean_AUC": auc_clean,
            "차이_bp": round((auc_leak - auc_clean) * 10000, 1),
            "분할_동일_확인": 분할_동일,
            "assert_4종": disc,
        },
        "Pipeline_CV": cv,
        "무작위_AUC_자기검증": {
            "auc": lower["무작위"]["auc"],
            "기대": "≈0.5 (지표 파이프라인 자기검증)",
            "pass": bool(abs(lower["무작위"]["auc"] - 0.5) <= 0.02),
        },
        "_roc": {
            "class_weight_None": roc["class_weight_None"],
            "class_weight_balanced": roc["class_weight_balanced"],
            "balanced_포인트": {
                "0.5": _point_at_threshold(proba_bal, yte, 0.5),
                "0.30": _point_at_threshold(proba_bal, yte, LR_BALANCED_THRESHOLD),
            },
        },
    }


def _point_at_threshold(proba, yte, thr) -> dict:
    """ROC 위의 작동점(fpr, tpr) — 임계값 이동이 '곡선 위의 점 이동'임을 그림으로 보인다."""
    pred = (proba >= thr).astype(int)
    tn = int(((pred == 0) & (np.asarray(yte) == 0)).sum())
    fp = int(((pred == 1) & (np.asarray(yte) == 0)).sum())
    fn = int(((pred == 0) & (np.asarray(yte) == 1)).sum())
    tp = int(((pred == 1) & (np.asarray(yte) == 1)).sum())
    return {
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "tpr": tp / (tp + fn) if (tp + fn) else 0.0,
        "혼동": [tn, fp, fn, tp],
    }


def discipline(Xtr, ytr, df) -> dict:
    """'fit 은 train 에만' 4종 + 의도 누수 탐지 — 이 레포가 재서 잰 값."""
    pipe = _lr_pipe("balanced").fit(Xtr, ytr)
    sc = pipe.named_steps["prep"].named_transformers_["num"].named_steps["sc"]
    imp = pipe.named_steps["prep"].named_transformers_["num"].named_steps["imp"]

    tr_mean = np.asarray(Xtr.mean(axis=0), dtype=float)
    full_mean = np.asarray(df[FEATURES].mean(axis=0), dtype=float)
    sc_mean = np.asarray(sc.mean_, dtype=float)
    diff_train = float(np.max(np.abs(sc_mean - tr_mean)))
    diff_full = float(np.max(np.abs(sc_mean - full_mean)))

    tr_med = np.asarray(Xtr.median(0), dtype=float)
    full_med = np.asarray(df[FEATURES].median(0), dtype=float)
    imp_stat = np.asarray(imp.statistics_, dtype=float)
    imp_diff_train = float(np.max(np.abs(imp_stat - tr_med)))
    imp_diff_full = float(np.max(np.abs(imp_stat - full_med)))

    # 시드·분할 재현: 같은 호출을 두 번 → 같은 행 집합
    _, Xte_a, _, _ = clf_split(df)
    _, Xte_b, _, _ = clf_split(df)
    split_stable = bool(list(Xte_a.index) == list(Xte_b.index))

    # csv 미추적 (git)
    ls = lambda args: subprocess.run(  # noqa: E731
        ["git", *args], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.split()
    data_tracked = [f for f in ls(["ls-files", "data"]) if f.strip()]
    # 10-10 리스크 해소: reports/ 예외 없이 *.csv 전부 미추적이 규율
    csv_tracked = [f for f in ls(["ls-files", "--", "*.csv"])]

    # 의도 누수: 전체에 fit 한 스케일러가 검사 1에 걸리는가
    sc_leak = StandardScaler().fit(df[FEATURES])
    leak_caught = bool(
        float(np.max(np.abs(np.asarray(sc_leak.mean_) - tr_mean))) > 1e-6
    )

    return {
        "1_스케일러_train통계": {
            "pass": bool(diff_train <= 1e-6 and diff_full > diff_train),
            "최대편차_train": diff_train,
            "최대편차_전체": diff_full,
        },
        "2_임퓨터_train통계": {
            "pass": bool(imp_diff_train == 0.0),
            "최대편차_train": imp_diff_train,
            "최대편차_전체": imp_diff_full,
        },
        "3_시드_분할_재현": {
            "pass": bool(split_stable and SEED == 42 and TEST_SIZE == 0.2),
            "재실행_동일": split_stable,
            "SEED": SEED,
            "TEST_SIZE": TEST_SIZE,
        },
        "4_csv_미추적": {
            "pass": bool(not data_tracked and not csv_tracked),
            "data_추적된_파일": data_tracked,
            "data_외_csv_추적": csv_tracked,
        },
        "의도누수_탐지": {
            "pass": leak_caught,
            "설명": "전체 데이터에 fit 한 스케일러는 검사 1에 걸린다(구분력 실증)",
        },
    }
