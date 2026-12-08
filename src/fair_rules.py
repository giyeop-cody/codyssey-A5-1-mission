"""공정 비교용 규칙 베이스라인 — ML 과 같은 6개 입력만 사용한다(credit_score 접근 금지).

src/rules.py 의 규칙은 '은행이 이미 보유한 점수' 로 credit_score 를 읽는다(비대칭 비교).
이 모듈은 그 비대칭을 없앤 비교군이다: 6규칙 if-else 점수제, 임계 4 이상이면 거절(1).
"""
from __future__ import annotations

import pandas as pd

THRESHOLD = 4


def score_row(row: pd.Series) -> int:
    s = 0
    if row["overdue_count_6m"] >= 2:      # F1 최근 6개월 연체 2회 이상
        s += 2
    if row["debt_ratio"] > 0.6:           # F2 부채비율 60% 초과
        s += 2
    if row["annual_income"] < 2500:       # F3 연 소득 2,500만원 미만
        s += 2
    if row["age"] < 25:                   # F4 나이 25세 미만
        s += 1
    if row["spending_score"] > 85:        # F5 소비점수 85 초과
        s += 1
    if row["credit_card_count"] >= 4:     # F6 신용카드 4장 이상
        s += 1
    return s


def score(df: pd.DataFrame) -> pd.Series:
    return df.apply(score_row, axis=1)
