"""미션 요구사항 자체 점검 — 원문 조항(요구 1~4 + 권장)과 자체 항목 검사.

[원문] = 미션 정의서에 적힌 조항 · [자체] = 이 레포가 스스로에게 건 추가 검사.
미달이면 exit 1 (제출 직전 ALL PASS 확인용).
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def j(name: str):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "", spec: bool = True) -> None:
    results.append(("[원문]" if spec else "[자체]", name, bool(ok), detail))


def main() -> int:
    met, reg, ens = j("metrics.json"), j("regression.json"), j("ensemble.json")
    facts = j("data_facts.json")
    gates = j("gates.json")
    readme = read(ROOT / "README.md")
    # 요약 README + 상세 문서 구조: 하한·갭 표는 docs 에 있어도 충족으로 본다.
    doc_all = readme + "\n" + "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").glob("*.md"))
    )
    rules_src = read(ROOT / "src" / "rules.py")

    if met is None or reg is None or ens is None:
        print("reports 미생성 — python scripts/run_all.py 를 먼저 실행하라")
        return 1

    # ── 요구 1: 데이터·Git ───────────────────────────────────────────────────
    check("data_gen.py 존재(미션 제공 코드 원본)", (ROOT / "data_gen.py").exists())
    check(
        "data_gen.py 가 첫 커밋 이후 수정되지 않았다(sha256 불변)",
        facts is not None
        and facts["해시"]["data_gen.py"]
        == __import__("hashlib").sha256((ROOT / "data_gen.py").read_bytes()).hexdigest(),
        facts["해시"]["data_gen.py"][:16] + "…",
    )
    check(
        "finance_data.csv 생성됨(10,000건)",
        (ROOT / "data" / "finance_data.csv").exists() and facts["데이터"]["행"] == 10000,
        f"행 {facts['데이터']['행']:,} · 연체율 {facts['데이터']['연체율']:.4f}",
    )
    gi = read(ROOT / ".gitignore")
    check(".gitignore 로 csv 업로드 차단", "*.csv" in gi and "data/" in gi)
    tracked_csv = subprocess.run(
        ["git", "ls-files", "--", "*.csv"], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.split()
    check(
        "csv 가 저장소에 없다(*.csv 전부 미추적 — 원문 '*.csv 업로드 금지' 문자 그대로)",
        tracked_csv == [],
        ",".join(tracked_csv) or "(추적 csv 0)",
    )

    # ── 요구 2: 규칙 베이스라인 ──────────────────────────────────────────────
    n_if = sum(isinstance(n, ast.If) for n in ast.walk(ast.parse(rules_src)))
    check("if-else 규칙 5개 이상", n_if >= 5, f"if 문 {n_if}개")
    r_full = met["규칙"]["전체"]
    check(
        "베이스라인 4지표(Acc/Prec/Rec/F1) 측정",
        all(k in r_full for k in ("acc", "prec", "rec", "f1")),
        f"acc {r_full['acc']:.4f} prec {r_full['prec']:.4f} rec {r_full['rec']:.4f} f1 {r_full['f1']:.4f}",
    )
    check(
        "README 비교표에 하한(전원거절)과 규칙이 함께",
        "전원 거절" in doc_all and "규칙" in doc_all and "전원 승인" in doc_all,
    )

    # ── 요구 3: 파이프라인 ───────────────────────────────────────────────────
    feat_src = read(ROOT / "src" / "features.py")
    check(
        "Pipeline/ColumnTransformer 사용",
        "ColumnTransformer" in feat_src and "Pipeline(" in feat_src,
    )
    check(
        "수치형: 대치(imputation) 후 스케일링",
        "SimpleImputer" in feat_src and "StandardScaler" in feat_src
        and feat_src.index("SimpleImputer") < feat_src.index("StandardScaler"),
    )
    check(
        "범주형 인코딩 분기 존재(이 데이터엔 범주형 컬럼 없음 → 충돌 기록)",
        "OneHotEncoder" in feat_src and "범주형" in readme,
    )
    disc = met["누수"]["assert_4종"]
    check(
        "fit 은 Train 에만(assert 4종 전부 PASS)",
        all(v["pass"] for v in disc.values()),
        " · ".join(f"{k}={'P' if v['pass'] else 'F'}" for k, v in disc.items()),
    )
    check(
        "스케일러 fit 구간 위반이면 잡히는 구분력(의도 누수 탐지)",
        disc["의도누수_탐지"]["pass"],
    )
    sp = met["분할"]
    check(
        "8:2 분할·random_state=42·stratified",
        sp["test_size"] == 0.2 and sp["random_state"] == 42 and sp["stratify"] == "is_overdue",
        f"train {sp['train']:,} / test {sp['test']:,} (양성 {sp['test_양성']})",
    )
    check(
        "Cross-Validation 5-fold",
        met["Pipeline_CV"]["cv"] == 5,
        f"AUC {met['Pipeline_CV']['auc_mean']:.4f} ± {met['Pipeline_CV']['auc_std']:.4f}",
    )

    # ── 요구 4-회귀 ──────────────────────────────────────────────────────────
    check(
        "Ridge·Lasso 모두 + α {0.01,0.1,1,10,100}",
        reg["알파그리드"] == [0.01, 0.1, 1.0, 10.0, 100.0]
        and "Ridge_계수" in reg["스윕"][0] and "Lasso_계수" in reg["스윕"][0],
    )
    check(
        "α 별 계수 변화 그래프",
        (ROOT / "figures" / "01_alpha_path.png").exists(),
    )
    check(
        "신용 점수 예측값이 0~1000 범위(최종결과물 2의 '출력')",
        reg["Ridge_1.0"]["예측값_범위"]["범위_0_1000_준수"],
        f"{reg['Ridge_1.0']['예측값_범위']['min']:.1f} ~ {reg['Ridge_1.0']['예측값_범위']['max']:.1f}",
    )
    r10 = reg["Ridge_1.0"]
    check(
        "RMSE·MAE·R² 중 2개 이상(→ 3개 전부 측정)",
        all(k in r10 for k in ("RMSE", "MAE", "R2")),
        f"RMSE {r10['RMSE']:.2f} MAE {r10['MAE']:.2f} R² {r10['R2']:.4f}",
    )

    # ── 요구 4-분류 ──────────────────────────────────────────────────────────
    check(
        "class_weight='balanced' 적용(SMOTE 대체 사유 기록)",
        "class_weight_balanced" in met["LR"] and "imblearn" in readme,
        f"imblearn 설치 {facts['환경']['imblearn']} → 대체 사유 README 명시",
    )
    check("Confusion Matrix 시각화", (ROOT / "figures" / "02_confusion.png").exists())
    check(
        "ROC-AUC 곡선 + AUC 값 명시(그림·README)",
        (ROOT / "figures" / "03_roc.png").exists()
        and f"{met['LR']['class_weight_balanced']['auc']:.4f}" in readme,
    )

    # ── 요구 4-앙상블 ────────────────────────────────────────────────────────
    s = ens["탐색"]
    check(
        "RandomForest + GridSearchCV, 조합 ≤100(파라미터당 ≤5)",
        s["조합수"] <= 100 and all(len(v) <= 5 for v in s["param_grid"].values()),
        f"{s['조합수']}조합 {s['param_grid']}",
    )
    check(
        "(자체) 앙상블 판정: 단일 트리 비교군이 같은 프로토콜로 측정되어 있다(평가 Q1-6)",
        "단일트리_비교_train만_cv5" in ens and ens["단일트리_비교_train만_cv5"]["test_AUC"] > 0,
        spec=False,
    )
    check(
        "(권장) 특징중요도 그림 + 해석 3줄",
        (ROOT / "figures" / "04_importance.png").exists() and len(ens["importance_해석3줄"]) == 3,
    )
    check(
        "(보너스) Learning Curve",
        (ROOT / "figures" / "05_learning_curve.png").exists(),
        spec=False,
    )
    check(
        "(보너스) Custom Transformer(IncomeBucket)",
        "IncomeBucket" in feat_src, spec=False,
    )

    # ── 6·7절(2026-12-08 미션 갱신): 개발 환경·제약 사항 ─────────────────────
    req_txt = read(ROOT / "requirements.txt")
    check(
        "Python 3.10 이상을 README·requirements 에 명시(6절)",
        "3.10" in readme and "3.10" in req_txt and sys.version_info >= (3, 10),
        f"실행 python {sys.version.split()[0]}",
    )
    allowed = {"sklearn", "pandas", "numpy", "matplotlib", "seaborn"}
    local = {"src", "config", "conftest", "data_gen"}
    third: set[str] = set()
    code_files = [ROOT / "config.py", ROOT / "data_gen.py"] + [
        f for d in ("src", "scripts") for f in (ROOT / d).rglob("*.py")
    ]
    for f in code_files:
        for node in ast.walk(ast.parse(read(f))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for nm in names:
                top = nm.split(".")[0]
                if top not in sys.stdlib_module_names and top not in local and top != "__future__":
                    third.add(top)
    check(
        "필수 라이브러리(Scikit-learn·Pandas·NumPy·Matplotlib/Seaborn)만 import(7절)",
        third <= allowed,
        "외부 import: " + ", ".join(sorted(third)),
    )
    dl = ("torch", "tensorflow", "keras", "jax", "paddle", "mxnet")
    tracked_req = subprocess.run(
        ["git", "ls-files", "--", "requirements*.txt", "*/requirements*.txt"],
        cwd=str(ROOT), capture_output=True, text=True,
    ).stdout.split()
    dl_hits = [
        f"{rf}:{ln.strip()}"
        for rf in tracked_req
        for ln in read(ROOT / rf).splitlines()
        if not ln.lstrip().startswith("#") and any(ln.strip().lower().startswith(x) for x in dl)
    ]
    check(
        "딥러닝 프레임워크 미사용 — 코드 import·추적 requirements 어디에도 없음(7절)",
        not (third & set(dl)) and not dl_hits,
        "; ".join(dl_hits) or f"requirements {len(tracked_req)}개 검사",
    )

    # ── 라벨 의미 자체검사 (2026-10-07 정정의 재발 방지) ────────────────────
    lo = met["하한"]
    check(
        "하한 라벨 의미: 전원 승인=0예측(FP=TP=0) · 전원 거절=1예측(TN=FN=0)",
        lo["전원승인"]["혼동"][1] == 0 and lo["전원승인"]["혼동"][3] == 0
        and lo["전원거절"]["혼동"][0] == 0 and lo["전원거절"]["혼동"][2] == 0
        and lo["전원승인"]["acc"] > lo["전원거절"]["acc"],
        f"승인 acc {lo['전원승인']['acc']:.4f} > 거절 acc {lo['전원거절']['acc']:.4f} (다수클래스)",
        spec=False,
    )
    check(
        "G1 짝이 전원 승인(다수클래스) = 1−연체율(전체 모집단, 0예측 값)",
        facts is not None
        and abs(met["전원승인_전체데이터"]["acc"] - (1 - facts["데이터"]["연체율"])) < 1e-9,
        f"1 − {facts['데이터']['연체율']:.4f} = {1 - facts['데이터']['연체율']:.4f}",
        spec=False,
    )

    # ── 자체 항목 ────────────────────────────────────────────────────────────
    check(
        "무작위 예측 AUC ≈ 0.5(지표 파이프라인 점검)",
        met["무작위_AUC_자기검증"]["pass"],
        f"AUC {met['무작위_AUC_자기검증']['auc']:.4f}",
        spec=False,
    )
    check(
        "requirements.txt 에 scikit-learn 포함(버전 명세)",
        "scikit-learn" in read(ROOT / "requirements.txt"), spec=False,
    )
    check(
        "게이트 4/4 PASS(gates.json)",
        gates is not None and len(gates) == 4 and all(g["pass"] for g in gates.values()),
        spec=False,
    )
    check(
        "README 갭 표가 비어있지 않다 + 제출 상태 표기",
        "| (구현하며 채운다" not in readme
        and "제출 상태" in readme
        and "요구 1~8" in doc_all and "갭" in doc_all, spec=False,
    )
    check(
        "learning-map.md 에 단계·게이트 계획이 있다",
        "게이트" in read(ROOT / "docs" / "learning-map.md"), spec=False,
    )
    cc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "cross_check_readme.py")],
        capture_output=True, text=True,
    )
    cc_lines = [ln for ln in (cc.stdout + cc.stderr).strip().splitlines() if ln.strip()]
    check(
        "README 숫자가 reports/*.json 에서 재구성된다(cross_check)",
        cc.returncode == 0,
        "전수 대조 PASS" if cc.returncode == 0 else (cc_lines[-1][:120] if cc_lines else "exit " + str(cc.returncode)),
        spec=False,
    )
    check(
        "src/·scripts/ 에 흩어진 시드 리터럴 없음",
        not re.findall(
            r"(?<![\w_])seed\s*=\s*\d",
            " ".join(
                p.read_text(encoding="utf-8")
                for d in (ROOT / "src", ROOT / "scripts") if d.exists()
                for p in d.rglob("*.py")
            ),
        ),
        spec=False,
    )

    return report()


def report() -> int:
    spec = [r for r in results if r[0] == "[원문]"]
    own = [r for r in results if r[0] == "[자체]"]
    for tag, name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  {mark} {tag} {name}" + (f" — {detail}" if detail and not ok else ""))
    n_s, n_o = sum(1 for r in spec if r[2]), sum(1 for r in own if r[2])
    print("---- " + f"원문 {n_s}/{len(spec)} PASS · 자체 {n_o}/{len(own)} PASS" + " ----")
    return 0 if all(r[2] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
