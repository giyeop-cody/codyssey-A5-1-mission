"""A5-1 전역 상수 — 재현성의 단일 출처(single source of truth).

시드·분할·폴드·α 격자·피처 목록을 여기에만 둔다. src/·scripts/ 는 이 파일에서만 읽고
리터럴로 다시 쓰지 않는다(tests/test_repo_shape.py::test_시드_상수 가 이 규율을 검사).
"""
from __future__ import annotations

SEED = 42                 # 미션 요구: random_state=42 고정 필수
TEST_SIZE = 0.2           # 미션 요구: Train/Test 8:2 (분류는 stratified)
FOLDS = 5                 # 미션 권고: 5-fold Cross-Validation
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]   # 미션 지정 α 후보 (계수 변화 그래프용)

FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
TARGET_REG = "credit_score"    # 회귀 타깃 (0~1000)
TARGET_CLF = "is_overdue"      # 분류 타깃 (0/1, 양성=연체)

# ── 규칙 베이스라인 ──────────────────────────────────────────────────────────
RULE_THRESHOLD = 4        # 점수제 기본 임계(거절 확정선) — 스터디로그 결정 1
RULE_SWEEP = [4, 5, 6, 7] # 임계값 다이얼 스윕(학습맵 A5-1-T4)

# ── 분류 모델 ────────────────────────────────────────────────────────────────
LR_MAX_ITER = 3000
LR_BALANCED_THRESHOLD = 0.30   # 임계값 이동 시연(0.5 → 0.3, 스터디로그 결정 3)

# ── 앙상블(GridSearch) ───────────────────────────────────────────────────────
# 2 × 3 × 2 = 12조합 — 미션 권고 '총 탐색 조합 100개 이하' 준수(12 ≤ 100)
RF_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 6, 12],
    "min_samples_leaf": [1, 5],
}

# 단일 트리 비교군(앙상블 향상 판정용) — 같은 프로토콜 B(train 만 탐색·5-fold), 6조합
TREE_PARAM_GRID = {
    "max_depth": [None, 6, 12],
    "min_samples_leaf": [1, 5],
}

# ── 학습곡선(보너스) ─────────────────────────────────────────────────────────
# 상한 6,400 = train 8,000 × 4/5 (5-fold 에서 한 접기의 최대 학습 크기)
LC_SIZES = [800, 1600, 2400, 3200, 4000, 4800, 5600, 6400]
