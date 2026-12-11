"""그림 06 — 규칙 vs 머신러닝 판단 구조 비교 (발표 자료 보조 그림).

세 패널:
  (a) 배점 장벽: 규칙 점수는 계단, ML 은 연속 곡선 → 경계에 사람이 몰리는가
  (b) 고객 3명 분해: 같은 사람을 규칙(배점 기여)과 ML(가중 기여)이 다르게 본다
  (c) 점수 분포: 규칙 점수는 0~11 정수에 몰리고, ML 확률은 연속이다

라벨은 영문(환경 폰트가 한글 미지원). 수치는 실제 데이터에서 계산한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
import pathlib as _pl
sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from config import FEATURES, RULE_THRESHOLD
from src._common import ROOT, clf_split
from src.features import build_preprocessor
from src.rules import rule_score_row

CASES = [5420, 3650, 7977]

RULE_ORDER = [
    ("R4  credit < 450", 3),
    ("R1  overdue >= 2", 2),
    ("R2  debt > 0.6", 2),
    ("R3  income < 2500", 2),
    ("R5  age < 25", 1),
    ("R6  spending > 85", 1),
]


def _rule_hits(row) -> dict[str, int]:
    out = {}
    out["R4  credit < 450"] = 3 if row["credit_score"] < 450 else 0
    out["R1  overdue >= 2"] = 2 if row["overdue_count_6m"] >= 2 else 0
    out["R2  debt > 0.6"] = 2 if row["debt_ratio"] > 0.6 else 0
    out["R3  income < 2500"] = 2 if row["annual_income"] < 2500 else 0
    out["R5  age < 25"] = 1 if row["age"] < 25 else 0
    out["R6  spending > 85"] = 1 if row["spending_score"] > 85 else 0
    return out


def _fit_lr():
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv(ROOT / "finance_data.csv")
    Xtr, Xte, ytr, yte = clf_split(df)
    pipe = Pipeline(
        [("prep", build_preprocessor(FEATURES)),
         ("clf", LogisticRegression(max_iter=1000))]
    ).fit(Xtr, ytr)
    return df, pipe, Xtr, Xte, ytr, yte


def _panel_a(ax, pipe, df):
    """연체 이력이 변할 때 — 규칙은 계단, ML 은 연속."""
    allcols = list(FEATURES) + ["credit_score"]
    base = df[allcols].median()
    xs = np.linspace(0, 4, 161)

    rule_pts = []
    for v in xs:
        r = base.copy()
        r["overdue_count_6m"] = v
        s = 0
        s += 2 if v >= 2 else 0
        s += 2 if r["debt_ratio"] > 0.6 else 0
        s += 2 if r["annual_income"] < 2500 else 0
        s += 3 if r["credit_score"] < 450 else 0
        s += 1 if r["age"] < 25 else 0
        s += 1 if r["spending_score"] > 85 else 0
        rule_pts.append(s)

    grid = pd.DataFrame([base[FEATURES].values] * len(xs), columns=FEATURES)
    grid["overdue_count_6m"] = xs
    prob = pipe.predict_proba(grid)[:, 1]

    ax.step(xs, rule_pts, where="post", color="#d29922", lw=2.4,
            label="Rule score (left)")
    ax.axhline(RULE_THRESHOLD, color="#3fb950", ls="--", lw=1.3)
    ax.text(0.05, RULE_THRESHOLD + 0.12, f"reject line = {RULE_THRESHOLD}",
            color="#2f7d32", fontsize=7.5)
    ax.set_xlabel("overdue_count_6m  (others fixed at median)")
    ax.set_ylabel("rule score", color="#8a6d1f")
    ax.set_ylim(-0.4, 7.2)
    ax.tick_params(axis="y", colors="#8a6d1f")

    ax2 = ax.twinx()
    ax2.plot(xs, prob, color="#1f6feb", lw=2.4, label="ML probability (right)")
    ax2.set_ylabel("ML default probability", color="#1f6feb")
    ax2.set_ylim(-0.02, 1.02)
    ax2.tick_params(axis="y", colors="#1f6feb")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left", framealpha=0.95)
    ax.set_title("(a) Rule jumps, ML ramps", fontsize=10, pad=8)
    ax.grid(alpha=0.22)


def _panel_b(ax, pipe, df):
    """고객 3명 — 규칙 배점 기여 vs ML 가중 기여."""
    row = df.loc[CASES[0]]
    hits = _rule_hits(row)
    names = [k for k, _ in RULE_ORDER]
    vals = [hits[k] for k in names]

    bars = ax.barh(range(len(names)), vals, color=[
        "#f85149" if v else "#30363d" for v in vals
    ], edgecolor="#0d1117")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        if v:
            ax.text(v - 0.12, i, str(v), va="center", ha="right",
                    fontsize=8.5, color="white", fontweight="bold")
        else:
            ax.text(0.08, i, "0", va="center", fontsize=8, color="#8b949e")
    ax.axvline(RULE_THRESHOLD, color="#3fb950", ls="--", lw=1.4)
    ax.text(RULE_THRESHOLD + 0.08, len(names) - 0.55, f"threshold {RULE_THRESHOLD}",
            color="#2f7d32", fontsize=7.5)
    ax.set_xlim(0, 4.6)
    ax.set_xlabel("points contributed")
    ax.set_title(f"(b) Customer #{CASES[0]}: rule score = {sum(vals)}  → REJECT",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25)


def _panel_c(ax, df, pipe, Xte, yte):
    """규칙 점수 분포 vs ML 확률 분포."""
    test = df.loc[Xte.index]
    rs = [rule_score_row(r) for _, r in test.iterrows()]
    prob = pipe.predict_proba(Xte)[:, 1]

    ax.hist(rs, bins=np.arange(-0.5, 11.5, 1), color="#d29922", alpha=0.85,
            edgecolor="#0d1117", label="rule score (0-11)")
    ax.axvline(RULE_THRESHOLD, color="#3fb950", ls="--", lw=1.4)
    ax.set_xlabel("rule score")
    ax.set_ylabel("customers")
    ax.set_title("(c) Rule score sits on integers", fontsize=10, pad=8)
    ax.set_ylim(0, 760)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.95)

    ax2 = ax.inset_axes([0.52, 0.55, 0.45, 0.40])
    ax2.hist(prob, bins=40, color="#58a6ff", alpha=0.9)
    ax2.set_title("ML probability (0-1)", fontsize=6.5, pad=2)
    ax2.tick_params(labelsize=6)
    ax2.grid(alpha=0.2)


def main():
    df, pipe, Xtr, Xte, ytr, yte = _fit_lr()
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.edgecolor": "#d0d7de", "text.color": "#1f2328",
                         "axes.labelcolor": "#1f2328",
                         "xtick.color": "#57606a", "ytick.color": "#57606a"})
    fig = plt.figure(figsize=(14.5, 4.3))
    gs = fig.add_gridspec(1, 3, wspace=0.52, left=0.05, right=0.985,
                          bottom=0.17, top=0.86)
    _panel_a(fig.add_subplot(gs[0, 0]), pipe, df)
    _panel_b(fig.add_subplot(gs[0, 1]), pipe, df)
    _panel_c(fig.add_subplot(gs[0, 2]), df, pipe, Xte, yte)
    fig.suptitle("Rule vs Machine Learning — how the same decision is made",
                 fontsize=11.5)
    out = ROOT / "figures" / "06_rule_vs_ml.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
