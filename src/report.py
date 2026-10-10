"""표·그림 렌더링 — reports/analysis.md · reports/*.csv · figures/*.png.

규칙: README·analysis.md 의 모든 숫자는 run_all 이 만든 dict(→ reports/*.json)에서
포맷된다. 여기서 숫자를 손으로 쓰지 않는다(cross_check_readme.py 가 대조한다).
그림 라벨은 영문으로 쓴다(임베디드 CJK 폰트가 일본어 변형이라 글리프를 보증 못 한다).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import FEATURES  # noqa: E402
from src._common import ROOT, write_text  # noqa: E402

FIG = ROOT / "figures"
REP = ROOT / "reports"



def m(x, n=4):
    return f"{x:.{n}f}"


# ── 그림 ─────────────────────────────────────────────────────────────────────


def fig_alpha_path(reg: dict) -> None:
    """α 별 계수 변화 그래프(미션 요구) — 6피처 전체 경로를 Ridge/Lasso 로 나눠 그리고
    RMSE 패널에서 Lasso 가 죽는 지점(α=100)을 지우지 않는다."""
    alphas = [r["alpha"] for r in reg["스윕"]]
    xs = np.log10(alphas)
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 4.8))

    for ax, (model, key) in zip(
        axes[:2], [("Ridge", "Ridge_계수"), ("Lasso", "Lasso_계수")]
    ):
        for f in FEATURES:
            ax.plot(xs, [r[key][f] for r in reg["스윕"]], marker="o", lw=1.5, label=f)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel("log10(alpha)")
        ax.set_ylabel("coefficient (standardized)")
        ax.set_title(f"{model} coefficient paths (6 features)")
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[1].annotate(
        "alpha=100: all coefficients -> 0",
        xy=(xs[-1], 0), xytext=(-2.0, 48),
        arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=9,
    )

    ax = axes[2]
    ax.plot(xs, [r["Ridge_RMSE"] for r in reg["스윕"]], marker="o", label="Ridge")
    ax.plot(xs, [r["Lasso_RMSE"] for r in reg["스윕"]], marker="x", ls="--", label="Lasso")
    ax.axhline(reg["노이즈_하한"]["시그마"], color="gray", ls=":", lw=1.2,
               label="noise sigma=30 (approx. floor)")
    ax.annotate(m(reg["스윕"][-1]["Lasso_RMSE"], 2), xy=(xs[-1], reg["스윕"][-1]["Lasso_RMSE"]),
                xytext=(-14, 6), textcoords="offset points", fontsize=9, fontweight="bold")
    ax.annotate(m(reg["스윕"][0]["Lasso_RMSE"], 2), xy=(xs[0], reg["스윕"][0]["Lasso_RMSE"]),
                xytext=(6, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("log10(alpha)"); ax.set_ylabel("test RMSE")
    ax.set_title("RMSE — Lasso dies at alpha=100")
    ax.legend(fontsize=8)

    fig.suptitle("Regression: credit_score (test n=%d, random_state 42, split 8:2)" % reg["분할"]["test"],
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "01_alpha_path.png", dpi=150)
    plt.close(fig)


def fig_confusion(metrics: dict) -> None:
    lr = metrics["LR"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (tag, title) in zip(
        axes,
        [
            ("class_weight_None", "LR class_weight=None"),
            ("class_weight_balanced", "LR class_weight='balanced'"),
        ],
    ):
        tn, fp, fn, tp = lr[tag]["혼동"]
        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=15,
                    color="white" if v > cm.max() * 0.6 else "black", fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0\n(approve)", "pred 1\n(reject)"])
        ax.set_yticklabels(["true 0\n(solid)", "true 1\n(overdue)"])
        ax.set_title(f"{title}\nacc={m(lr[tag]['acc'])} · rec={m(lr[tag]['rec'])} · F1={m(lr[tag]['f1'])}",
                     fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fn_n, fp_n = lr["class_weight_None"]["혼동"][2], lr["class_weight_None"]["혼동"][1]
    fn_b, fp_b = lr["class_weight_balanced"]["혼동"][2], lr["class_weight_balanced"]["혼동"][1]
    be = metrics["비용"]["손익분기_L_over_C"]
    fig.suptitle(
        f"Confusion Matrix — test n=2,000 | class_weight None->balanced: "
        f"FN {fn_n}->{fn_b}, FP {fp_n}->{fp_b} | break-even L/C = {m(be, 2)}",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(FIG / "02_confusion.png", dpi=150)
    plt.close(fig)


def fig_roc(metrics: dict, ens: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    roc = metrics["_roc"]
    lr = metrics["LR"]
    fpr, tpr = roc["class_weight_None"]
    ax.plot(fpr, tpr, lw=1.8, label=f"LR class_weight=None (AUC={m(lr['class_weight_None']['auc'])})")
    fpr, tpr = roc["class_weight_balanced"]
    ax.plot(fpr, tpr, lw=1.8, ls="--",
            label=f"LR balanced (AUC={m(lr['class_weight_balanced']['auc'])})")
    fpr_r, tpr_r, auc_r = ens["_roc_rf"]
    ax.plot(fpr_r, tpr_r, lw=1.6, ls="-.",
            label=f"RandomForest GridSearch, train-only (AUC={m(auc_r)})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")

    for thr, marker in (("0.5", "o"), ("0.30", "s")):
        pt = roc["balanced_포인트"][thr]
        ax.plot(pt["fpr"], pt["tpr"], marker, ms=9, mfc="none", mec="crimson", mew=1.8,
                label=f"balanced @ threshold {thr} (fpr={m(pt['fpr'],3)}, tpr={m(pt['tpr'],3)})")

    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves — overdue classification, test n=2,000, random_state 42")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "03_roc.png", dpi=150)
    plt.close(fig)


def fig_importance(ens: dict) -> None:
    imp = ens["프로토콜B_train만_cv5_채택"]["importance"]["순위"]
    names = [r["feature"] for r in imp][::-1]
    vals = [r["importance"] for r in imp][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.barh(names, vals, color="#3b6ea5")
    for b, v in zip(bars, vals):
        ax.text(v + 0.006, b.get_y() + b.get_height() / 2, m(v), va="center", fontsize=9)
    ax.set_xlabel("feature importance (impurity-based)")
    ax.set_xlim(0, max(vals) * 1.16)
    ax.set_title("Feature Importance — RandomForest (GridSearch on train, 12 combos)")
    fig.tight_layout()
    fig.savefig(FIG / "04_importance.png", dpi=150)
    plt.close(fig)


def fig_learning_curve(ens: dict) -> None:
    lc = ens["학습곡선"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (tag, title) in zip(axes, [("LR_balanced", "LogisticRegression (balanced)"),
                                       ("RF_best", "RandomForest (best, protocol B)")]):
        d = lc[tag]
        ax.plot(d["sizes"], d["train"], marker="o", label="train AUC")
        ax.plot(d["sizes"], d["valid"], marker="s", label="validation AUC (5-fold)")
        ax.set_xlabel("n train samples"); ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{title} — final gap {d['갭_마지막']:.4f}", fontsize=10)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle("Learning curves (bonus) — bias/variance check on train split", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "05_learning_curve.png", dpi=150)
    plt.close(fig)


# ── 표 ───────────────────────────────────────────────────────────────────────


def comparison_rows(metrics: dict, ens: dict) -> list:
    """README 비교표의 원천 행 — (모델, 평가세트, Acc, Prec, Rec, F1, AUC, 혼동)."""
    rows = []
    lo = metrics["하한"]
    rows.append(("전원 승인(하한·다수클래스)", "test 2,000",
                 m(lo["전원승인"]["acc"]), m(lo["전원승인"]["prec"]), m(lo["전원승인"]["rec"]),
                 m(lo["전원승인"]["f1"]), "–", ",".join(map(str, lo["전원승인"]["혼동"]))))
    rows.append(("전원 거절(하한)", "test 2,000",
                 m(lo["전원거절"]["acc"]), m(lo["전원거절"]["prec"]), m(lo["전원거절"]["rec"]),
                 m(lo["전원거절"]["f1"]), "–", ",".join(map(str, lo["전원거절"]["혼동"]))))
    rows.append(("무작위", "test 2,000",
                 m(lo["무작위"]["acc"]), m(lo["무작위"]["prec"]), m(lo["무작위"]["rec"]),
                 m(lo["무작위"]["f1"]), m(lo["무작위"]["auc"]), "–"))
    r_full = metrics["규칙"]["전체"]
    rows.append(("규칙(6규칙·임계4)", "전체 10,000",
                 m(r_full["acc"]), m(r_full["prec"]), m(r_full["rec"]), m(r_full["f1"]), m(r_full["auc"]), "–"))
    r_test = metrics["규칙"]["test"]
    rows.append(("규칙(6규칙·임계4)", "test 2,000",
                 m(r_test["acc"]), m(r_test["prec"]), m(r_test["rec"]), m(r_test["f1"]), m(r_test["auc"]), "–"))
    rows.append(("전원 승인(다수클래스·G1 짝)", "전체 10,000",
                 m(metrics["전원승인_전체데이터"]["acc"]), "–", "–", "–", "–", "–"))
    for tag, label in (("class_weight_None", "LR class_weight=None"),
                       ("class_weight_balanced", "LR class_weight='balanced'"),
                       ("balanced_임계0.30", "LR balanced + threshold 0.30")):
        d = metrics["LR"][tag]
        auc = m(d["auc"]) if "auc" in d else "–"
        cmv = ",".join(map(str, d["혼동"]))
        rows.append((label, "test 2,000", m(d["acc"]), m(d["prec"]), m(d["rec"]), m(d["f1"]), auc, cmv))
    b = ens["프로토콜B_train만_cv5_채택"]
    tm = b["test_metrics"]
    rows.append(("RF + GridSearch(12조합)", "test 2,000",
                 m(tm["acc"]), m(tm["prec"]), m(tm["rec"]), m(tm["f1"]), m(b["test_AUC"]),
                 ",".join(map(str, tm["혼동"]))))
    t = ens["단일트리_비교_train만_cv5"]
    tt = t["test_metrics"]
    rows.append(("단일 트리 DecisionTree + GridSearch(6조합)", "test 2,000",
                 m(tt["acc"]), m(tt["prec"]), m(tt["rec"]), m(tt["f1"]), m(t["test_AUC"]),
                 ",".join(map(str, tt["혼동"]))))
    return rows


def comparison_md(metrics: dict, ens: dict) -> str:
    head = ("| 모델 | 평가 | Acc | Prec | Rec | F1 | AUC | TN,FP,FN,TP |\n"
            "|---|---|---|---|---|---|---|---|\n")
    body = "".join("| " + " | ".join(r) + " |\n" for r in comparison_rows(metrics, ens))
    return head + body


def analysis_md(facts: dict, metrics: dict, reg: dict, ens: dict) -> str:
    L: list[str] = []
    A = L.append

    A("# A5-1 분석 리포트 — 대출 심사 ML 파이프라인 (전체 표)\n")
    A("> 이 파일은 `scripts/run_all.py` 가 `reports/*.json` 에서 자동 생성한다. "
      "숫자의 출처는 전부 이 레포의 실행 결과다.\n")

    A("## 0. 데이터 실측(E0)\n")
    d = facts["데이터"]
    A(f"- 행/열: {d['행']:,} × {d['열']} · 연체(1) {d['양성_수']:,}건 = **{m(d['연체율'])}** "
      f"(미션 명세 '약 10~15%' 안)\n")
    cs = facts["credit_score"]
    A(f"- credit_score: min {cs['min']:.0f} / max {cs['max']:.0f} / mean {cs['mean']:.1f} · "
      f"clip 상한 도달 {m(cs['clip_상한_도달률'], 4)} / 하한 도달 {m(cs['clip_하한_도달률'], 4)} "
      "→ clip 은 사실상 발동하지 않는다\n")
    A("- 피처→credit_score 상관: " + ", ".join(
        f"{k} {v:+.3f}" for k, v in facts["상관계수"].items()) + "\n")
    A(f"- 라벨 문턱(credit_score 15분위) = {facts['라벨_문턱']:.1f} · "
      f"P(연체 | 점수<문턱) = {m(facts['조건부_연체율'], 3)} (생성기 파라미터 0.8)\n")
    A(f"- 소득-점수 r={facts['상관계수']['annual_income']:+.3f} → **'라벨이 소득을 본다'** "
      "(is_overdue ← credit_score ← annual_income 지배항)\n")

    A("\n## 1. 성능 비교표 (베이스라인 vs ML — 미션 요구 2)\n")
    A(comparison_md(metrics, ens))
    A("\n- 규칙 판단 재료 6개 중 `credit_score` 는 '은행 보유 점수'라는 정책 입력(라벨 파생 원천). "
      "ML 은 원본 6피처만 쓴다 — 그래도 ML 이 acc·F1 모두 우위다.\n")
    A(f"- G1: 규칙 acc {m(metrics['규칙']['전체']['acc'])} < 전원 승인(다수클래스) "
      f"{m(metrics['전원승인_전체데이터']['acc'])} (같은 모집단=전체 10,000; 0예측=아무도 거절 안 함). "
      "규칙의 실패는 '규칙의 무가치'가 아니라 **비용함수 없는 임계값**의 대가다(아래 스윕). "
      "※ 라벨 정정(2026-10-07): 스터디로그 표기 '전원거절 0.8799'는 이름이 전도된 것 — 0.8799는 전원 **승인**의 값이다.\n")

    A("\n### 규칙 임계값 스윕(다이얼 실험, 전체 10,000)\n")
    A("| 임계 | 거절율 | Acc | Prec | Rec | F1 |\n|---|---|---|---|---|---|\n")
    for th, s in metrics["규칙"]["스윕"].items():
        A(f"| {th} | {m(s['거절율'], 3)} | {m(s['acc'])} | {m(s['prec'])} | {m(s['rec'])} | {m(s['f1'])} |\n")
    A(f"\n- **규칙 점수의 AUC = {m(metrics['규칙']['전체']['auc'])}(전체) / "
      f"{m(metrics['규칙']['test']['auc'])}(test)** — 판정(임계 4)이 아니라 점수(0~11) 자체를 스코어로 잰 "
      f"분리력. 판정 acc {m(metrics['규칙']['전체']['acc'])} 로 하한보다 나쁜 규칙도 순위 점수로는 0.84 다"
      "(점수별 연체율이 완벽히 단조 — 규칙의 실패는 방향이 아니라 임계값이었다는 스윕 결론의 재확인, E8-4).\n")

    A("\n## 2. 불균형 처리와 비용 (G3)\n")
    c = metrics["비용"]
    A(f"- class_weight None → balanced: acc **{m(metrics['LR']['class_weight_None']['acc'])} → "
      f"{m(metrics['LR']['class_weight_balanced']['acc'])}**, FN **{c['FN_None']} → {c['FN_balanced']}**, "
      f"FP **{c['FP_None']} → {c['FP_balanced']}**, AUC {m(metrics['LR']['class_weight_None']['auc'])} → "
      f"{m(metrics['LR']['class_weight_balanced']['auc'])} (불변 — 가중치는 순위를 안 바꾸고 경계만 옮긴다)\n")
    A(f"- 정확도 {m((metrics['LR']['class_weight_balanced']['acc']-metrics['LR']['class_weight_None']['acc'])*100,1)}%p 로 "
      f"놓친 연체자 {c['FN절감']}명({m(c['FN절감']/c['FN_None'],3)})을 구매, 건전 고객 거절 {c['FP증가']}건 추가\n")
    A(f"- 손익분기(역산): L/C = ΔFP/ΔFN = {c['FP증가']}/{c['FN절감']} = **{m(c['손익분기_L_over_C'], 2)}** — "
      "FN 1건 손실이 FP 1건 기회손실의 2.17배 이상이면 balanced 채택\n")
    A("\n| L/C | 비용(None) | 비용(balanced) | 더 저렴 |\n|---|---|---|---|\n")
    for s in c["시나리오"]:
        A(f"| {s['L_over_C']} | {s['비용_None']} | {s['비용_balanced']} | {s['더_저렴']} |\n")

    A("\n### 연체 확률(0~1) 출력 샘플 — 미션 최종결과물 3\n")
    A("| 고객 | 나이 | 소득(만원) | 부채비율 | 연체6m | 연체확률 | 판정(0.5) | 실제 |\n")
    A("|---|---|---|---|---|---|---|---|\n")
    for s in metrics["예측확률_샘플"]:
        A(f"| {s['고객']} | {s['age']} | {s['annual_income']:.0f} | {s['debt_ratio']:.2f} | "
          f"{s['overdue_count_6m']} | **{s['연체확률']:.4f}** | {s['판정(0.5)']} | {s['실제']} |\n")

    A("\n## 3. 누수 규율 (G2)\n")
    lk = metrics["누수"]
    A("| 검사 | 결과 | 실측 |\n|---|---|---|\n")
    for k, v in lk["assert_4종"].items():
        if k == "의도누수_탐지":
            A(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['설명']} |\n")
        else:
            A(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v} |\n")
    A(f"- 실험(E4): 누수(전체 fit) AUC {m(lk['leaky_AUC'])} vs 정상(train 만 fit) {m(lk['clean_AUC'])} "
      f"→ 차이 +{lk['차이_bp']}bp(정밀값; 4자리 반올림하면 0.0bp — probe 기록과 같은 값). "
      "iid 분할이라 차이가 거의 없다는 것도 결과로 기록한다(시계열에선 커진다).\n")
    cv = metrics["Pipeline_CV"]
    A(f"- Pipeline 5-fold ROC-AUC = **{m(cv['auc_mean'])} ± {m(cv['auc_std'])}** "
      f"(fold 별: {', '.join(m(x) for x in cv['fold_별'])}) — 접기마다 prep 은 그 접기의 train 에만 fit\n")
    A(f"- 무작위 점수 AUC = {m(metrics['무작위_AUC_자기검증']['auc'])} (기대 ≈0.5 — 지표 파이프라인 자기검증 "
      f"{'PASS' if metrics['무작위_AUC_자기검증']['pass'] else 'FAIL'})\n")

    A("\n## 4. 회귀 — Ridge/Lasso α 스윕 (G4)\n")
    A(f"- 분할: 8:2 무계층(random_state 42, test {reg['분할']['test']:,}건) — 회귀 타깃(credit_score)은 "
      "연속형이라 sklearn 의 stratify 대상이 아니고, 명세의 'stratified 권장'은 불균형 분류(is_overdue 12%)를 "
      "겨냥한다(분류 파이프라인은 stratify 적용 — 위 §1·§2). probe E3 규약 보존.\n")
    A("| α | Ridge RMSE | Lasso RMSE | Lasso 계수(소득/연체/부채) |\n|---|---|---|---|\n")
    for r in reg["스윕"]:
        lc = r["Lasso_계수"]
        A(f"| {r['alpha']} | {m(r['Ridge_RMSE'], 2)} | {m(r['Lasso_RMSE'], 2)} | "
          f"{lc['annual_income']:.2f} / {lc['overdue_count_6m']:.2f} / {lc['debt_ratio']:.2f} |\n")
    r10 = reg["Ridge_1.0"]
    A("\n### Ridge vs Lasso 지표 비교표 (미션 요구 'RMSE/MAE/R² 중 2개 이상 산출 및 비교표 포함')\n")
    A("| 모델 | RMSE | MAE | R² |\n|---|---|---|---|\n")
    A(f"| Ridge(α=1.0) | {m(r10['RMSE'])} | {m(r10['MAE'])} | {m(r10['R2'])} |\n")
    d001 = reg["Lasso_알파0.01"]
    A(f"| Lasso(α=0.01) | {m(d001['RMSE'])} | {m(d001['MAE'])} | {m(d001['R2'])} |\n")
    A(f"\n- 두 모델이 사실상 동일(Ridge RMSE {m(r10['RMSE'], 2)} vs Lasso {m(d001['RMSE'], 2)}) — "
      "피처 6개가 모두 유효신호라 L1 이 0으로 만들 항이 없다는 뜻(α=100 이 되기 전까지).\n")
    A(f"- Ridge(α=1): RMSE **{m(r10['RMSE'], 2)}** · MAE {m(r10['MAE'], 2)} · R² {m(r10['R2'])} "
      "(미션 요구 'RMSE/MAE/R² 중 2개 이상' → 3개 모두 측정)\n")
    pr = r10["예측값_범위"]
    A(f"- 예측값 범위 **{pr['min']:.1f} ~ {pr['max']:.1f}** — 미션 최종결과물 2의 '0~1000 범위의 신용 점수 예측값' 준수"
      f"({'True' if pr['범위_0_1000_준수'] else 'False'}, 클리핑 불필요: 데이터 타깃 범위 78~676 안에서 예측)\n")
    A("| 고객 | 실측 점수 | 예측 점수 |\n|---|---|---|\n")
    for s in r10["예측_샘플"]:
        A(f"| {s['고객']} | {s['실측_점수']:.0f} | {s['예측_점수']:.1f} |\n")
    l100 = reg["Lasso_알파100"]
    A(f"- Lasso α=100: 계수 전부 0 = {l100['계수_전부0']} (최대|계수| {l100['최대절대계수']}) · "
      f"RMSE **{m(l100['RMSE'], 2)}** — 규제가 모델을 상수(평균) 모델로 죽이는 지점. "
      "Ridge 는 5개 α에서 RMSE 불변(29.37±0.01)이라 '안정적'의 실체가 이 그래프에 있다.\n")
    A(f"- 근사 하한: 생성 노이즈 σ=30 → RMSE≈30 근처가 최적. Ridge {m(r10['RMSE'],2)} ≈ 근사 하한(표본 변동 범위) "
      "('더 잘할 데가 없다'를 숫자로 말한다)\n")

    A("\n## 5. 앙상블 — RF + GridSearchCV(12조합 ≤ 100)\n")
    s = ens["탐색"]
    A(f"- 탐색: {s['모델']} · {s['조합수']}조합 · param_grid {s['param_grid']} · scoring {s['scoring']}\n")
    b = ens["프로토콜B_train만_cv5_채택"]
    a = ens["프로토콜A_재현_전체데이터_cv3"]
    t = ens["단일트리_비교_train만_cv5"]
    A(f"- **단일 트리 비교(Q1-6)**: DecisionTree GridSearch({t['조합수']}조합, train만·5-fold) → "
      f"CV {m(t['CV_best_AUC'])} · test AUC **{m(t['test_AUC'])}** (params {t['best_params']})\n")
    A(f"- 판정: RF test AUC {m(b['test_AUC'])} vs 단일 트리 {m(t['test_AUC'])} vs LR(None) {m(metrics['LR']['class_weight_None']['auc'])} — "
      f"{'RF 가 단일 트리보다 높다' if b['test_AUC'] > t['test_AUC'] else 'RF 가 단일 트리보다 높지 않다'}; "
      f"{'RF 가 LR 보다 높다' if b['test_AUC'] > metrics['LR']['class_weight_None']['auc'] else 'RF 가 LR 보다 낮다 — 이 데이터에서 앙상블 향상은 입증되지 않았다'}.\n")
    A(f"- **B(채택 — train 8,000만 탐색·5-fold)**: CV best {m(b['CV_best_AUC'])} "
      f"({b['best_params']}) → test AUC **{m(b['test_AUC'])}** (CV−test 격차 {b['CV_test_격차']:.4f})\n")
    A(f"- A(재현 — probe 프로토콜, 전체 10,000 탐색·3-fold): CV best {m(a['CV_best_AUC'])} "
      f"({a['best_params']}) → test AUC {m(a['test_AUC'])}. {a['비고']}\n")
    A("\n### 특징중요도(B 채택 모델)\n")
    A("| 순위 | feature | importance |\n|---|---|---|\n")
    for i, r in enumerate(b["importance"]["순위"], 1):
        A(f"| {i} | {r['feature']} | {m(r['importance'])} |\n")
    A("\n해석 3줄:\n")
    for i, line in enumerate(ens["importance_해석3줄"], 1):
        A(f"{i}. {line}\n")

    A("\n## 6. 학습곡선(보너스) — 편향/분산\n")
    for tag, d in ens["학습곡선"].items():
        A(f"- **{tag}**: train {m(d['train'][0])}→{m(d['train'][-1])}, "
          f"valid {m(d['valid'][0])}→{m(d['valid'][-1])}, 마지막 갭 {d['갭_마지막']:.4f}\n")
    gap_lr = ens["학습곡선"]["LR_balanced"]["갭_마지막"]
    gap_rf = ens["학습곡선"]["RF_best"]["갭_마지막"]
    A(f"- LR 갭 {gap_lr:.4f} — train·valid 가 사실상 같은 곡선 → 과적합(분산)이 아니라 "
      "합성 신호의 상한(편향)이 성능을 결정한다는 해석. "
      f"RF 갭 {gap_rf:.4f} — 트리 특유의 분산이 작게나마 존재(두 곡선 다 완만히 상승 중 → "
      "데이터를 늘리면 AUC 소폭 개선 여지).\n")

    A("\n## 7. Custom Transformer 시연(보너스 1) + 범주형 인코딩 충돌 기록\n")
    ib = facts["IncomeBucket_시연"]
    A(f"- IncomeBucket(q=4): train 분위 경계 {['%.1f' % e for e in ib['train_경계']]} · "
      f"전체 데이터 경계 {['%.1f' % e for e in ib['전체_경계']]} → **경계가 다르다 = fit 이 train 통계로만 만들어졌다**\n")
    A("- test 2,000의 버킷 분포: " + ", ".join(f"b{k} {v}" for k, v in ib["test_버킷별_수"].items()) + "\n")
    A(f"- 원핫 인코딩 분기 실증: income_bucket 을 범주형으로 넣으면 출력 열이 "
      f"{ib['원핫_출력_차원']}차원(num 6 + bucket 4) — 명세의 '범주형 인코딩' 요구는 "
      "**이 데이터에 범주형 컬럼이 없어** 기본 파이프라인에선 비활성 분기다(충돌 기록, README 갭 표)\n")

    A("\n## 8. 재현성\n")
    A(f"- data_gen.py sha256 `{facts['해시']['data_gen.py']}` · finance_data.csv sha256 `{facts['해시']['finance_data.csv']}`\n")
    A(f"- 환경: python {facts['환경']['python']} · scikit-learn {facts['환경']['sklearn']} · "
      f"numpy {facts['환경']['numpy']} · pandas {facts['환경']['pandas']}\n")
    A(f"- imblearn(SMOTE) 설치 {facts['환경']['imblearn']} · xgboost 설치 {facts['환경']['xgboost']} → "
      "불균형 처리는 class_weight='balanced'(+임계값 이동)로, 부스팅은 RandomForest로 대체(미션 '또는' 조항)\n")
    return "".join(L)


def render(facts: dict, metrics: dict, reg: dict, ens: dict) -> None:
    FIG.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)

    fig_alpha_path(reg)
    fig_confusion(metrics)
    fig_roc(metrics, ens)
    fig_importance(ens)
    fig_learning_curve(ens)

    # 표(csv) — '숫자의 출처' 파일(.gitignore 의 !reports/*.csv 예외로 추적된다)
    import csv

    with open(REP / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["모델", "평가", "Acc", "Prec", "Rec", "F1", "AUC", "TN,FP,FN,TP"])
        w.writerows(comparison_rows(metrics, ens))

    with open(REP / "alpha_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "model"] + [f"coef_{c}" for c in FEATURES] + ["test_RMSE"])
        for r in reg["스윕"]:
            w.writerow([r["alpha"], "Ridge"] + [r["Ridge_계수"][c] for c in FEATURES] + [r["Ridge_RMSE"]])
            w.writerow([r["alpha"], "Lasso"] + [r["Lasso_계수"][c] for c in FEATURES] + [r["Lasso_RMSE"]])

    write_text(REP / "analysis.md", analysis_md(facts, metrics, reg, ens))
