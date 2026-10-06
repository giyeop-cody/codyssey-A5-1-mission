"""데이터 파이프라인(미션 요구 3) — ColumnTransformer + 누수 방어.

- 수치형: SimpleImputer(median) → StandardScaler (순서 고정: 대치 후 스케일링)
- 범주형: OneHotEncoder 분기 — **이 데이터에는 범주형 컬럼이 없다**(명세 충돌).
  build_preprocessor(num, cat) 는 범주형이 생기면 그대로 동작하고, 그 사실을
  tests/test_no_leak.py::test_범주형_인코딩_분기_동작(합성데이터) 과
  IncomeBucket 시연으로 입증한다. 충돌 자체는 README 갭 표에 기록.
- fit 은 Pipeline 안에서 train 에만 — 요구 3의 "반드시"를 주장이 아니라 구조로 지킨다.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(num_cols, cat_cols=()) -> ColumnTransformer:
    """수치형(대치→스케일링) + 범주형(최빈값 대치→원핫) ColumnTransformer.

    cat_cols 가 비어 있으면 수치형 분기만 만든다(이 데이터의 상태).
    """
    num = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]
    )
    parts = [("num", num, list(num_cols))]
    if cat_cols:
        cat = Pipeline(
            [
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        parts.append(("cat", cat, list(cat_cols)))
    return ColumnTransformer(parts)


class IncomeBucket(BaseEstimator, TransformerMixin):
    """보너스 1 — 파생변수 생성기 Custom Transformer.

    annual_income 을 q-분위 구간으로 버킷팅해 income_bucket 열을 추가한다.
    **경계 edges_ 는 fit 에 넘어온(train) 분위수로만 정한다** — transform 에서 분위수를
    새로 계산하는 순간 test 정보가 새어 들어온다. 이 경계가 train 통계임은
    tests/test_no_leak.py::test_IncomeBucket_경계는_train_통계 가 증명.

    용도는 '시연'이다(스터디로그 결정 1): 모델 기본 입력에는 넣지 않는다.
    라벨 생성식의 지배 피처를 다시 파생해 넣는 것은 데이터를 임의 수정하는 것과
    같은 해석 위험을 만들기 때문.
    """

    def __init__(self, q: int = 4):
        self.q = q

    def fit(self, X, y=None):
        col = self._col(X)
        qs = np.linspace(0, 1, self.q + 1)[1:-1]
        self.edges_ = np.unique(np.quantile(np.asarray(col, dtype=float), qs))
        return self

    def transform(self, X):
        col = self._col(X)
        buckets = np.digitize(np.asarray(col, dtype=float), self.edges_)
        if hasattr(X, "columns"):
            out = X.copy()
            out["income_bucket"] = buckets
            return out
        return np.column_stack([np.asarray(X), buckets])

    @staticmethod
    def _col(X):
        if hasattr(X, "columns"):
            return X["annual_income"]
        return np.asarray(X)[:, 0]
