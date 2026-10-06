"""누수·규율 검사(미션 요구 3의 증명) — 'fit 은 Train 에만'을 주장이 아니라 assert 로 제출한다.

4종 원칙(스터디로그 07-implementation-guide):
  1. 스케일러 통계는 train 에서 왔다 (전체 평균이면 실패해야 구분력이 있다)
  2. 임퓨터 통계도 train 에서
  3. 시드·분할 규약은 config 단일 출처 + 재실행 동일
  4. csv 는 git 추적 금지
부가: 의도로 누수를 심으면 검사에 걸린다(구분력) · IncomeBucket 경계도 train 통계 ·
범주형 인코딩 분기 동작(합성) · 분할 규약 보존(probe 파티션과 동일) ·
게이트 산출물과 산 채 재계산 대조.
"""
from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FOLDS, FEATURES, SEED, TARGET_CLF, TEST_SIZE  # noqa: E402
from src import _common  # noqa: E402
from src.features import IncomeBucket, build_preprocessor  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return _common.ensure_data()


@pytest.fixture(scope="module")
def split(df):
    Xtr, Xte, ytr, yte = _common.clf_split(df)
    return df, Xtr, Xte, ytr, yte


# ── 1. 스케일러 ──────────────────────────────────────────────────────────────


def test_1_스케일러_통계는_train에서(split):
    """Pipeline 을 train 에 fit 하면 스케일러 mean_ 는 train 평균이고 전체 평균이 아니다."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df, Xtr, Xte, ytr, yte = split
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    ).fit(Xtr, ytr)
    sc = pipe.named_steps["prep"].named_transformers_["num"].named_steps["sc"]
    tr_mean = np.asarray(Xtr.mean(0), dtype=float)
    full_mean = np.asarray(df[FEATURES].mean(0), dtype=float)
    assert np.allclose(sc.mean_, tr_mean, atol=1e-6), "스케일러 mean_ 가 train 평균과 다르다"
    assert not np.allclose(sc.mean_, full_mean, atol=1e-3), (
        "스케일러 mean_ 가 전체 평균과 같다 — 전체 fit 누수 의심"
    )


# ── 2. 임퓨터 ────────────────────────────────────────────────────────────────


def test_2_임퓨터_통계도_train에서(split):
    """median 대치 통계도 train 의 중앙값이어야 한다."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df, Xtr, Xte, ytr, yte = split
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(FEATURES)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    ).fit(Xtr, ytr)
    imp = pipe.named_steps["prep"].named_transformers_["num"].named_steps["imp"]
    tr_med = np.asarray(Xtr.median(0), dtype=float)
    assert np.allclose(imp.statistics_, tr_med, atol=1e-12), (
        "임퓨터 statistics_ 가 train 중앙값과 다르다"
    )


# ── 3. 시드·분할 ─────────────────────────────────────────────────────────────


def test_3_시드_분할_규약과_재현(df):
    """SEED=42·8:2·stratified·5-fold 는 config 에 한 곳, 재실행해도 같은 파티션."""
    assert (SEED, TEST_SIZE, FOLDS) == (42, 0.2, 5)
    _, Xte_a, _, _ = _common.clf_split(df)
    _, Xte_b, _, _ = _common.clf_split(df)
    assert list(Xte_a.index) == list(Xte_b.index), "같은 호출인데 분할이 흔들린다"
    src = (ROOT / "src" / "_common.py").read_text(encoding="utf-8")
    assert "stratify=y" in src, "분류 분할에 stratify 가 없다"


def test_3b_분할_규약_보존(split):
    """피처만 넣은 분할 == 전체 df 분할(같은 행 집합) — probe E1 파티션 보존 증명."""
    from sklearn.model_selection import train_test_split

    df, Xtr, Xte, ytr, yte = split
    tr2, te2 = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df[TARGET_CLF]
    )
    assert set(Xte.index) == set(te2.index), "전체 df 분할이 파티션을 바꿨다"
    assert set(Xtr.index) == set(tr2.index)


# ── 4. csv 미추적 ────────────────────────────────────────────────────────────


def test_4_csv를_커밋하지_않는다():
    """data/ 는 비어 있고, 추적된 csv 는 reports/ 아래만."""
    ls = lambda args: [  # noqa: E731
        f for f in subprocess.run(
            ["git", *args], cwd=str(ROOT), capture_output=True, text=True
        ).stdout.split() if f.strip()
    ]
    assert ls(["ls-files", "data"]) == [], "data/ 아래 추적된 파일이 있다"
    outside = [f for f in ls(["ls-files", "--", "*.csv"]) if not f.startswith("reports/")]
    assert outside == [], f"reports/ 밖 csv 가 추적된다: {outside}"


# ── 구분력(의도 누수가 걸리는가) ────────────────────────────────────────────


def test_의도로_누수를_심으면_검사1에_걸린다(split):
    """전체 데이터에 fit 한 스케일러는 test_1 의 기준에서 반드시 실패해야 한다(검사의 구분력)."""
    from sklearn.preprocessing import StandardScaler

    df, Xtr, Xte, ytr, yte = split
    sc_leak = StandardScaler().fit(df[FEATURES])
    tr_mean = np.asarray(Xtr.mean(0), dtype=float)
    assert not np.allclose(sc_leak.mean_, tr_mean, atol=1e-3), (
        "전체 fit 스케일러가 train 평균과 구분되지 않는다 — 검사가 무의미해진다"
    )


# ── IncomeBucket(보너스 1) ──────────────────────────────────────────────────


def test_IncomeBucket_경계는_train_통계(split):
    """버킷 경계가 train 분위수와 일치(전체 분위수와는 다르다) — 파생변수의 누수 방어."""
    df, Xtr, Xte, ytr, yte = split
    b = IncomeBucket(q=4).fit(Xtr)
    tr_edges = np.unique(np.quantile(np.asarray(Xtr["annual_income"], float), np.linspace(0, 1, 5)[1:-1]))
    full_edges = np.unique(np.quantile(np.asarray(df["annual_income"], float), np.linspace(0, 1, 5)[1:-1]))
    assert np.allclose(b.edges_, tr_edges, atol=1e-9), "경계가 train 분위수가 아니다"
    assert not np.allclose(b.edges_, full_edges, atol=1e-9), "경계가 전체 분위수와 같다 — 누수"
    out = b.transform(Xte)
    assert "income_bucket" in out.columns and out["income_bucket"].between(0, 3).all()


def test_범주형_인코딩_분기_동작():
    """명세의 '범주형 인코딩' 분기가 실제로 동작함을 합성 데이터로 입증(명세 충돌 기록용)."""
    import pandas as pd

    toy = pd.DataFrame(
        {
            "annual_income": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
            "debt_ratio": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "grade": ["a", "b", "a", "c", "b", "c"],
        }
    )
    pre = build_preprocessor(["annual_income", "debt_ratio"], ["grade"])
    out = np.asarray(pre.fit_transform(toy))
    assert out.shape == (6, 5), f"num 2 + grade 3종 = 5열이어야 한다: {out.shape}"


# ── 규칙 개수(요구 2) ────────────────────────────────────────────────────────


def test_규칙은_if_else_5개_이상():
    tree = ast.parse((ROOT / "src" / "rules.py").read_text(encoding="utf-8"))
    n_if = sum(isinstance(n, ast.If) for n in ast.walk(tree))
    assert n_if >= 5, f"if-else 규칙이 5개 미만이다: {n_if}"


# ── 산출물 대조(산 채로 재계산) ─────────────────────────────────────────────


def test_게이트_산출물과_재계산이_일치(split):
    """커밋된 reports/metrics.json 숫자가 지금 코드로 다시 잰 값과 같은가(드리프트 검사)."""
    f = ROOT / "reports" / "metrics.json"
    if not f.exists():
        pytest.skip("reports 미생성 — run_all 을 먼저 실행")
    met = json.loads(f.read_text(encoding="utf-8"))
    from src import rules as rules_mod
    from src._common import clf_metrics

    df, Xtr, Xte, ytr, yte = split
    m_now = clf_metrics(df[TARGET_CLF], rules_mod.rule_predict(df))
    m_rec = met["규칙"]["전체"]
    for k in ("acc", "prec", "rec", "f1"):
        assert abs(m_now[k] - m_rec[k]) < 1e-9, f"규칙 {k} 드리프트: {m_now[k]} vs {m_rec[k]}"
