"""공통 유틸 — 데이터 적재·분할·지표·기록.

모든 숫자는 여기를 거쳐 reports/*.json 으로 나간다(README 의 숫자는 그 파일에서만 복사).
분할 규약은 스터디로그 probe(experiments/probe_a5_1.py, E1·E3)와 줄 단위로 같다:
  - 분류: train_test_split(test_size=0.2, random_state=42, stratify=is_overdue)
  - 회귀: train_test_split(test_size=0.2, random_state=42)  ← 회귀라 계층 없음
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "finance_data.csv"

# ── 데이터 ───────────────────────────────────────────────────────────────────


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def ensure_data() -> pd.DataFrame:
    """data/finance_data.csv 가 없으면 미션 원본 data_gen.py 를 data/ cwd 로 실행해 만든다.

    생성기는 시드 42 로 고정 → 어느 환경에서 다시 만들어도 같은 csv (sha256 로 증명).
    """
    if not DATA_CSV.exists():
        DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(ROOT / "data_gen.py")],
            cwd=str(DATA_CSV.parent),
            check=True,
            capture_output=True,
            text=True,
        )
    return pd.read_csv(DATA_CSV)


# ── 분할 (probe 규약 보존) ──────────────────────────────────────────────────


def clf_split(df: pd.DataFrame):
    """분류용 8:2 stratified 분할 — X 는 6피처만, 인덱스를 그대로 실어 나른다.

    규칙 평가에 credit_score 열이 필요하므로 호출자는 df.loc[Xte.index] 로 test 행 전체를
    꺼낼 수 있다(피처만 넣은 분할과 전체 df 분할이 같은 행 집합을 고른다는 것은
    tests/test_no_leak.py::test_분할_재현_및_규약_보존 이 증명).
    """
    from config import FEATURES, SEED, TARGET_CLF, TEST_SIZE

    X = df[FEATURES]
    y = df[TARGET_CLF]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    return Xtr, Xte, ytr, yte


def reg_split(df: pd.DataFrame):
    """회귀용 8:2 분할(무계층) — probe E3 과 동일 규약."""
    from config import FEATURES, SEED, TARGET_REG, TEST_SIZE

    X = df[FEATURES]
    y = df[TARGET_REG]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


# ── 지표 ─────────────────────────────────────────────────────────────────────


def clf_metrics(y_true, y_pred, score=None) -> dict:
    """Accuracy·Precision·Recall·F1 (+score 가 있으면 AUC) — 전부 zero_division 허용.

    하한 모델(전원거절)은 precision 이 정의되지 않는데, 그 사실도 0.0 으로 '측정'되게 둔다.
    """
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if score is not None:
        out["auc"] = float(roc_auc_score(y_true, score))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out["혼동"] = [int(v) for v in cm.ravel()]  # [TN, FP, FN, TP]
    return out


def reg_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# ── 기록 ─────────────────────────────────────────────────────────────────────


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(x: float, n: int = 4) -> str:
    return f"{x:.{n}f}"
