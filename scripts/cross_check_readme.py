"""README·docs 의 숫자를 reports/*.json 에서 재구성해 전수 대조한다.

목적: README 의 숫자가 하나라도 이 레포의 실행 결과와 어긋나면 붉어진다.
(원칙: '리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일에서만 복사한다')
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def j(name: str):
    return json.loads((REP / name).read_text(encoding="utf-8"))


def m(x: float, n: int = 4) -> str:
    return f"{x:.{n}f}"


def expected_strings() -> dict[str, str]:
    met, reg, ens, facts = j("metrics.json"), j("regression.json"), j("ensemble.json"), j("data_facts.json")
    lr_n = met["LR"]["class_weight_None"]
    lr_b = met["LR"]["class_weight_balanced"]
    c = met["비용"]
    b = ens["프로토콜B_train만_cv5_채택"]
    r_full = met["규칙"]["전체"]
    r10 = reg["Ridge_1.0"]
    top1 = b["importance"]["순위"][0]

    return {
        "연체율(%)": f"{facts['데이터']['연체율']*100:.2f}%",
        "규칙 acc": m(r_full["acc"]),
        "규칙 prec": m(r_full["prec"]),
        "규칙 rec": m(r_full["rec"]),
        "규칙 f1": m(r_full["f1"]),
        "규칙 auc(점수·전체)": m(r_full["auc"]),
        "규칙 auc(점수·test)": m(met["규칙"]["test"]["auc"]),
        "전원승인(전체·G1) acc": m(met["전원승인_전체데이터"]["acc"]),
        "전원승인(test) acc": m(met["하한"]["전원승인"]["acc"]),
        "전원거절(test) acc": m(met["하한"]["전원거절"]["acc"]),
        "회귀 예측값 범위": f"{reg['Ridge_1.0']['예측값_범위']['min']:.1f} ~ {reg['Ridge_1.0']['예측값_범위']['max']:.1f}",
        "LR None acc": m(lr_n["acc"]),
        "LR None rec": m(lr_n["rec"]),
        "LR balanced acc": m(lr_b["acc"]),
        "LR balanced rec": m(lr_b["rec"]),
        "LR balanced f1": m(lr_b["f1"]),
        "LR AUC": m(lr_b["auc"]),
        "FN·FP 이동": f"FN {c['FN_None']}→{c['FN_balanced']}, FP {c['FP_None']}→{c['FP_balanced']}",
        "손익분기": f"{c['FP증가']}/{c['FN절감']} ≈ {m(c['손익분기_L_over_C'], 2)}",
        "Pipeline CV": f"{m(met['Pipeline_CV']['auc_mean'])} ± {m(met['Pipeline_CV']['auc_std'])}",
        "Ridge RMSE": m(r10["RMSE"], 2),
        "Ridge MAE": m(r10["MAE"], 2),
        "Ridge R2": m(r10["R2"]),
        "Lasso100 RMSE": m(reg["Lasso_알파100"]["RMSE"], 2),
        "Lasso 첫 RMSE": m(reg["스윕"][0]["Lasso_RMSE"], 2),
        "RF CV best": m(b["CV_best_AUC"]),
        "RF test AUC": m(b["test_AUC"]),
        "RF acc": m(b["test_metrics"]["acc"]),
        "RF prec": m(b["test_metrics"]["prec"]),
        "RF rec": m(b["test_metrics"]["rec"]),
        "RF f1": m(b["test_metrics"]["f1"]),
        "importance 1위": f"{top1['feature']} {m(top1['importance'])}",
        "소득 상관": m(facts["상관계수"]["annual_income"], 3),
        "조합수": str(ens["탐색"]["조합수"]),
        "단일트리 acc": m(ens["단일트리_비교_train만_cv5"]["test_metrics"]["acc"]),
        "단일트리 prec": m(ens["단일트리_비교_train만_cv5"]["test_metrics"]["prec"]),
        "단일트리 rec": m(ens["단일트리_비교_train만_cv5"]["test_metrics"]["rec"]),
        "단일트리 f1": m(ens["단일트리_비교_train만_cv5"]["test_metrics"]["f1"]),
        "단일트리 test AUC": m(ens["단일트리_비교_train만_cv5"]["test_AUC"]),
        **fair_strings(),
    }


def _pct(new: float, old: float) -> str:
    return f"약 {(new / old - 1) * 100:.0f}%"


def fair_strings() -> dict[str, str]:
    """공정 비교(같은 6피처 규칙 vs ML) 표와 향상률 요약 문장의 숫자."""
    fc, met = j("fair-comparison.json"), j("metrics.json")
    rule, rf_oof = fc["same_features_rule"], fc["rf_oof_threshold"]
    lr = met["LR"]["class_weight_None"]
    out: dict[str, str] = {}
    for key, row in (("공정규칙", rule), ("RF OOF임계", rf_oof)):
        out[f"{key} 행"] = " | ".join(m(row[k]) for k in ("acc", "prec", "rec", "f1", "auc")) \
            + " | " + ",".join(str(x) for x in row["혼동"]) + " |"
    out["RF OOF 임계값"] = f"**{fc['rf_threshold']:.2f}**"
    out["F1 향상률(RF)"] = f"F1-Score {_pct(rf_oof['f1'], rule['f1'])} 향상**({m(rule['f1'])}→{m(rf_oof['f1'])}"
    out["F1 향상률(LR)"] = f"LR 은 {_pct(lr['f1'], rule['f1'])}"
    out["AUC 향상률(LR)"] = f"AUC {_pct(lr['auc'], rule['auc'])} 향상**({m(rule['auc'])}→{m(lr['auc'])}"
    out["AUC 향상률(RF)"] = f"RF 는 {_pct(rf_oof['auc'], rule['auc'])}"
    return out


def main() -> int:
    quiet = "--quiet" in sys.argv
    # README + docs 전체를 대상으로 대조한다(요약 README + 상세 문서 구조 지원).
    sources = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    text = "\n".join(p.read_text(encoding="utf-8") for p in sources if p.exists())
    readme = text
    missing = {k: v for k, v in expected_strings().items() if v not in readme}
    if missing:
        if not quiet:
            print("문서 대조 FAIL — reports 와 어긋나는(또는 빠진) 숫자:")
            for k, v in missing.items():
                print(f"  {k}: '{v}' 가 README 에 없다")
            print("README·docs 표를 reports 기준으로 다시 쓰라.")
        return 1
    if not quiet:
        print(f"문서 대조 PASS — 전부({len(expected_strings())}개) reports/*.json 에서 재구성됨")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
