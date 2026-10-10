"""규칙 기반 베이스라인(미션 요구 2) — if-else 점수제 6규칙.

설계(스터디로그 03-decision-log 결정 1): '점수제(6규칙, 합 ≥ 임계)' 를 택했다.
하나라도 걸리면 거절하는 하드룰은 precision 이 붕괴하고, 임계값이라는 다이얼이 없으면
"임계값의 대가"를 측정할 수 없기 때문. 임계 스윕(4/5/6/7)이 그 다이얼 실험이다.

규칙 판단 재료 6개 중 credit_score 는 '은행이 이미 보유한 점수'라는 정책 입력으로 썼다
(연체 라벨이 credit_score 에서 파생하므로 **ML 입력 6피처에는 절대 넣지 않는다** — 그건 누수다.
이 비대칭은 README 비교표에 명시).
"""
from __future__ import annotations

import pandas as pd

from config import RULE_SWEEP, RULE_THRESHOLD

# (ID, 설명, 배점) — 배점 합계 11, 기본 임계 4
RULES = [
    ("R1", "최근 6개월 연체 2회 이상", 2),
    ("R2", "부채비율 60% 초과", 2),
    ("R3", "연 소득 2,500만원 미만", 2),
    ("R4", "신용점수 450 미만", 3),
    ("R5", "나이 25세 미만", 1),
    ("R6", "소비점수 85 초과", 1),
]


def rule_score_row(row: pd.Series) -> int:
    """한 명의 규칙 점수 — 규칙 하나가 if 문 하나다(미션: 'if-else 조건문 활용')."""
    s = 0
    if row["overdue_count_6m"] >= 2:      # R1
        s += 2
    if row["debt_ratio"] > 0.6:           # R2
        s += 2
    if row["annual_income"] < 2500:       # R3
        s += 2
    if row["credit_score"] < 450:         # R4
        s += 3
    if row["age"] < 25:                   # R5
        s += 1
    if row["spending_score"] > 85:        # R6
        s += 1
    return s


def rule_score(d: pd.DataFrame) -> pd.Series:
    return d.apply(rule_score_row, axis=1)


def rule_predict(d: pd.DataFrame, threshold: int = RULE_THRESHOLD) -> pd.Series:
    """점수 ≥ 임계 → 1(거절: 연체 예상), else 0(승인)."""
    preds = []
    for s in rule_score(d):
        if s >= threshold:
            preds.append(1)   # 거절(연체 예상)
        else:
            preds.append(0)   # 승인
    return pd.Series(preds, index=d.index, dtype=int)


def sweep_thresholds(d: pd.DataFrame, y, thresholds=None) -> dict:
    """임계값 다이얼 실험(학습맵 A5-1-T4) — acc 만 보면 거절율이라는 밸브가 안 보인다."""
    from src._common import clf_metrics

    out = {}
    for th in (thresholds or RULE_SWEEP):
        pred = rule_predict(d, threshold=th)
        m = clf_metrics(y, pred)
        m["거절율"] = float(pred.mean())
        out[str(th)] = m
    return out


def rule_report(d: pd.DataFrame, y) -> dict:
    """규칙 요약 — 평가 모집단을 '전체 10,000'으로 밝힌다(G1 의 짝 규약, probe E1 과 동일).

    auc 는 판정(임계 4)이 아니라 '점수(0~11) 자체'를 스코어로 잰 분리력 —
    원문 최종결과물 1 의 비교표(Acc·F1·AUC)에서 규칙 행까지 채우는 값(E8-4, 스터디로그).
    """
    from sklearn.metrics import roc_auc_score

    from src._common import clf_metrics

    pred = rule_predict(d)
    m = clf_metrics(y, pred)
    m["거절율"] = float(pred.mean())
    m["auc"] = float(roc_auc_score(y, rule_score(d)))
    return {
        "규칙수": len(RULES),
        "임계": RULE_THRESHOLD,
        "배점": {rid: pts for rid, _, pts in RULES},
        "전체": m,
    }
