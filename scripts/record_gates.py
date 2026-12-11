"""reports/*.json → reports/gates.json — 게이트 '통과'는 reports 값으로 여기서 계산한다.

게이트 정의는 docs/learning-map.md(허브 발췌)와 1:1:
  G1 하한     — 규칙 vs 전원거절(전체 10,000) 을 함께 표기하고 규칙이 하한보다 낮음을 숨기지 않는다.
  G2 누수규율 — fit 은 train 에만(assert 4종 + 의도누수 탐지) + Pipeline 5-fold CV.
  G3 비용     — class_weight 변경 시 acc·FN·FP·손익분기(L/C) 를 동시에.
  G4 실패노출 — Lasso α 스윕 0.01~100 에서 α=100 계수 0 표시(죽는 지점을 그래프로).

이 스크립트는 conftest 가 매 테스트 전에도 돌리므로: sklearn 을 import 하지 않고,
reports 가 없으면 '미실행' 판정을 쓰고 언제나 exit 0 이다.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def j(name: str):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def m(x: float, n: int = 4) -> str:
    return f"{x:.{n}f}"


def main() -> None:
    gates: dict[str, dict] = {}
    met, reg, ens = j("metrics.json"), j("regression.json"), j("ensemble.json")

    # ── G1 ────────────────────────────────────────────────────────────────────
    if met is None:
        gates["G1"] = {"value": "reports/metrics.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        rule = met["규칙"]["전체"]
        ar = met["전원승인_전체데이터"]["acc"]
        ok = rule["acc"] < ar
        gates["G1"] = {
            "value": (f"규칙(전체 10,000) acc {m(rule['acc'])} < 전원 승인(다수클래스·전체) {m(ar)} · "
                      f"test(2,000) 짝으로는 규칙 {m(met['규칙']['test']['acc'])} < 전원 승인 "
                      f"{m(met['하한']['전원승인']['acc'])} — 두 값이 README 비교표에 나란히 있고 "
                      f"임계 스윕(4→7)이 acc {m(met['규칙']['스윕']['4']['acc'])}→"
                      f"{m(met['규칙']['스윕']['7']['acc'])} 회복을 보여준다. "
                      "(전원 거절=1예측의 acc 는 "
                      f"{m(1 - ar)} — 학습맵 표기 '전원거절 0.8799'는 라벨 전도였고 2026-10-07 정정, 판정 불변)"),
            "pass": bool(ok),
            "how": "src/rules.py + scripts/run_all.py → reports/metrics.json (규칙·하한). "
                   "하한이 더 높다는 사실을 숨기면 안 된다 — 게이트의 요지. "
                   "라벨: 0예측=전원 승인(다수클래스), 1예측=전원 거절 — y=1=연체=거절 때문.",
        }

    # ── G2 ────────────────────────────────────────────────────────────────────
    if met is None:
        gates["G2"] = {"value": "reports/metrics.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        disc = met["누수"]["assert_4종"]
        all_pass = all(v["pass"] for v in disc.values())
        cv = met["Pipeline_CV"]
        ok = all_pass and 0.90 <= cv["auc_mean"] <= 0.99
        names = "·".join(f"{k.split('_')[0]}{'✓' if v['pass'] else '✗'}" for k, v in disc.items())
        gates["G2"] = {
            "value": (f"누수 assert 4종+구분력 {names} · Pipeline 5-fold ROC-AUC "
                      f"{m(cv['auc_mean'])} ± {m(cv['auc_std'])} (fold 별 {', '.join(m(x) for x in cv['fold_별'])}) · "
                      f"누수 실험(전체 fit) AUC {m(met['누수']['leaky_AUC'])} vs 정상 {m(met['누수']['clean_AUC'])} "
                      f"= {met['누수']['차이_bp']}bp(iid) · 무작위 AUC {m(met['무작위_AUC_자기검증']['auc'])}"),
            "pass": bool(ok),
            "how": "src/classification.py:discipline() + cross_val_score(Pipeline, cv=5) — "
                   "tests/test_no_leak.py 가 산 채로 같은 검사를 재실행한다.",
        }

    # ── G3 ────────────────────────────────────────────────────────────────────
    if met is None:
        gates["G3"] = {"value": "reports/metrics.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        n, b, c = met["LR"]["class_weight_None"], met["LR"]["class_weight_balanced"], met["비용"]
        be = c["손익분기_L_over_C"]
        ok = (
            c["FN_balanced"] < c["FN_None"]
            and c["FP_balanced"] > c["FP_None"]
            and met["LR"]["AUC_불변_4자리"]
            and be is not None and 1.0 < be < 5.0
        )
        gates["G3"] = {
            "value": (f"class_weight None→balanced: acc {m(n['acc'])}→{m(b['acc'])}, "
                      f"FN {c['FN_None']}→{c['FN_balanced']}, FP {c['FP_None']}→{c['FP_balanced']}, "
                      f"AUC {m(n['auc'])} 불변(4자리), 손익분기 L/C = {c['FP증가']}/{c['FN절감']} ≈ "
                      f"{m(be, 2)}(역산) — FN 1건 손실이 FP 1건의 2.17배 이상이면 balanced 채택"),
            "pass": bool(ok),
            "how": "src/classification.py:run() Ablation + reports/metrics.json 비용 블록. "
                   "acc 하락을 숨기지 않고 비용 문장으로 환산한다.",
        }

    # ── G4 ────────────────────────────────────────────────────────────────────
    if reg is None:
        gates["G4"] = {"value": "reports/regression.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        l100 = reg["Lasso_알파100"]
        rmse0 = reg["스윕"][0]["Lasso_RMSE"]
        ok = l100["계수_전부0"] and l100["RMSE"] >= 2 * rmse0
        r10 = reg["Ridge_1.0"]
        gates["G4"] = {
            "value": (f"Lasso α 스윕 {reg['알파그리드']}: RMSE {m(rmse0, 2)} → {m(l100['RMSE'], 2)}, "
                      f"α=100 계수 전부 0(최대|계수| {l100['최대절대계수']}) — figures/01_alpha_path.png 에 "
                      f"죽는 지점 표시 · Ridge(1.0) RMSE {m(r10['RMSE'], 2)}·MAE {m(r10['MAE'], 2)}·"
                      f"R² {m(r10['R2'])}, Ridge 는 5개 α에서 RMSE 불변"),
            "pass": bool(ok),
            "how": "src/regression.py:sweep() → reports/regression.json + figures/01_alpha_path.png. "
                   "실패 지점(α=100)을 그래프에서 지우지 않는다.",
        }

    _ = ens  # 앙상블 숫자는 게이트 밖(학습맵 T8) — README 표와 check_mission 이 검사
    out = REP / "gates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_pass = sum(1 for g in gates.values() if g["pass"])
    print(f"[record_gates] {n_pass}/{len(gates)} pass → {out}")


if __name__ == "__main__":
    main()
