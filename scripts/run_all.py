"""A5-1 전체 재현 파이프라인 — data → E0 facts → 분류 → 회귀 → 앙상블 → 표·그림.

규칙: README·analysis.md 의 모든 숫자는 여기서 만든 reports/*.json 에서 나온다.
실행: `python scripts/run_all.py` (data/finance_data.csv 가 없으면 미션 원본 data_gen.py 로 자동 생성)
"""
from __future__ import annotations

import importlib.util
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import _common, classification, ensemble, fair_comparison, regression, report  # noqa: E402
from src.features import IncomeBucket, build_preprocessor  # noqa: E402
from config import FEATURES, SEED  # noqa: E402


def stage(name, fn):
    t0 = time.time()
    print(f"[run_all] {name} …", flush=True)
    out = fn()
    print(f"[run_all]   {name} {time.time() - t0:.1f}s", flush=True)
    return out


def have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def facts(df) -> dict:
    """E0 — 데이터 실측·해시·환경·IncomeBucket 시연."""
    import sklearn

    y = df["is_overdue"]
    thr = df["credit_score"].quantile(0.15)
    Xtr, Xte, _, _ = _common.clf_split(df)

    # IncomeBucket(보너스 1) — 경계가 train 통계로만 만들어지는 증거
    bucket = IncomeBucket(q=4).fit(Xtr)
    bucket_full = IncomeBucket(q=4).fit(df[FEATURES])
    binned_te = bucket.transform(Xte)
    counts = binned_te["income_bucket"].value_counts().sort_index()
    binned_tr = bucket.transform(Xtr)
    dim = build_preprocessor(FEATURES, ["income_bucket"]).fit_transform(binned_tr).shape[1]

    import pandas as pd

    return {
        "데이터": {
            "행": int(len(df)),
            "열": int(df.shape[1]),
            "양성_수": int(y.sum()),
            "연체율": float(y.mean()),
            "컬럼": list(df.columns),
        },
        "credit_score": {
            "min": float(df["credit_score"].min()),
            "max": float(df["credit_score"].max()),
            "mean": float(df["credit_score"].mean()),
            "clip_상한_도달률": float((df["credit_score"] >= 1000).mean()),
            "clip_하한_도달률": float((df["credit_score"] <= 0).mean()),
        },
        "상관계수": {
            c: float(np.corrcoef(df[c], df["credit_score"])[0, 1]) for c in FEATURES
        },
        "라벨_문턱": float(thr),
        "조건부_연체율": float(df.loc[df["credit_score"] < thr, "is_overdue"].mean()),
        "분할_구성": {
            "train": int(len(Xtr)),
            "test": int(len(Xte)),
            "test_양성": int(Xte.index.size and df.loc[Xte.index, "is_overdue"].sum()),
        },
        "해시": {
            "data_gen.py": _common.sha256_file(ROOT / "data_gen.py"),
            "finance_data.csv": _common.sha256_file(_common.DATA_CSV),
        },
        "환경": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "imblearn": have("imblearn"),
            "xgboost": have("xgboost"),
        },
        "IncomeBucket_시연": {
            "train_경계": [float(e) for e in bucket.edges_],
            "전체_경계": [float(e) for e in bucket_full.edges_],
            "test_버킷별_수": {f"b{k}": int(v) for k, v in counts.items()},
            "원핫_출력_차원": int(dim),
        },
    }


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    t0 = time.time()
    df = stage("데이터 확보(필요시 data_gen.py 실행)", _common.ensure_data)
    f = stage("E0 데이터 실측", lambda: facts(df))
    m = stage("분류(규칙·하한·LR·누수·CV·비용)", lambda: classification.run(df))
    r = stage("회귀(Ridge/Lasso α 스윕)", lambda: regression.sweep(df))
    e = stage("앙상블(RF GridSearch A/B·학습곡선)", lambda: ensemble.run(df))
    fc = stage("공정 비교(같은 6피처 규칙·RF OOF 임계)",
               lambda: fair_comparison.run(df, e["프로토콜B_train만_cv5_채택"]["best_params"]))
    stage("표·그림 렌더", lambda: report.render(f, m, r, e))

    _common.write_json(ROOT / "reports" / "data_facts.json", f)
    _common.write_json(ROOT / "reports" / "metrics.json", strip_private(m))
    _common.write_json(ROOT / "reports" / "regression.json", r)
    _common.write_json(ROOT / "reports" / "ensemble.json", strip_private(e))
    _common.write_json(ROOT / "reports" / "fair-comparison.json", fc)

    print("\n[run_all] 요약")
    print(f"  연체율 {f['데이터']['연체율']:.4f} · test 양성 {m['분할']['test_양성']}")
    print(f"  G1 규칙(전체) acc {m['규칙']['전체']['acc']:.4f} < 전원승인(다수클래스) {m['전원승인_전체데이터']['acc']:.4f}")
    print(f"  G3 acc {m['LR']['class_weight_None']['acc']:.4f}→{m['LR']['class_weight_balanced']['acc']:.4f}"
          f" · FN {m['비용']['FN_None']}→{m['비용']['FN_balanced']}"
          f" · FP {m['비용']['FP_None']}→{m['비용']['FP_balanced']}"
          f" · L/C {m['비용']['손익분기_L_over_C']:.4f}")
    print(f"  G2 CV {m['Pipeline_CV']['auc_mean']:.4f} ± {m['Pipeline_CV']['auc_std']:.4f}"
          f" · 누수 {m['누수']['차이_bp']}bp")
    print(f"  G4 Lasso RMSE {r['스윕'][0]['Lasso_RMSE']:.2f}→{r['Lasso_알파100']['RMSE']:.2f}"
          f" · Ridge(1.0) R² {r['Ridge_1.0']['R2']:.4f}")
    print(f"  RF(B) CV {e['프로토콜B_train만_cv5_채택']['CV_best_AUC']:.4f}"
          f" → test {e['프로토콜B_train만_cv5_채택']['test_AUC']:.4f}"
          f" · RF(A 재현) {e['프로토콜A_재현_전체데이터_cv3']['test_AUC']:.4f}")
    print(f"  공정 비교 규칙 F1 {fc['same_features_rule']['f1']:.4f} · RF(OOF 임계 {fc['rf_threshold']:.2f}) F1 {fc['rf_oof_threshold']['f1']:.4f}")
    print(f"[run_all] 총 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
