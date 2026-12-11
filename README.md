# A5-1 — 대출 심사 ML 파이프라인

은행 대출 심사 시나리오에서 **규칙 기반 베이스라인 → 회귀 → 분류 → 앙상블**을 하나의 재현 가능한 파이프라인으로 묶은 제출물입니다.
모든 수치는 `scripts/run_all.py` 가 생성한 `reports/*.json` 에서만 인용하며, README 의 숫자는 `scripts/cross_check_readme.py` 가 전수 대조합니다.

| | |
|---|---|
| **발표 자료 (GitHub Pages)** | **https://giyeop-cody.github.io/codyssey-A5-1-mission/** |
| 발표 자료 (로컬) | `python3 -m http.server 8000` → <http://localhost:8000> |
| 전체 분석 표 | [`reports/analysis.md`](reports/analysis.md) |
| 게이트 판정 결과 | [`reports/gates.json`](reports/gates.json) |
| 제출 상태 | **제출 상태: 요구 1~8 전 조항 자체검사 PASS · 게이트 4/4 · pytest 18 passed** |

---

## 목차

1. [30초 요약](#1-30초-요약)
2. [데이터](#2-데이터)
3. [파이프라인 구조](#3-파이프라인-구조)
4. [실행 방법](#4-실행-방법)
5. [재현 방법](#5-재현-방법)
6. [결과](#6-결과)
7. [시각 자료](#7-시각-자료)
8. [산출물 지도](#8-산출물-지도)
9. [검증과 게이트](#9-검증과-게이트)
10. [제약과 갭](#10-제약과-갭)
11. [변경 이력](#11-변경-이력)

---

## 1. 30초 요약

| 질문 | 답 | 근거 |
|---|---|---|
| 규칙 베이스라인은 쓸 만한가? | **아니다.** acc 0.5516 로 "아무도 거절하지 않는 모델"(0.8799)보다 낮다 | `reports/metrics.json` |
| 왜 낮은가? | 판단 재료가 아니라 **임계값** 문제다. 임계 4→7 에서 acc 0.5516→0.8955 | `reports/analysis.md` §1 |
| ML 은 얼마나 나은가? | 같은 6피처 규칙 대비 **F1 약 57%**, **AUC 약 17%** 향상 | `reports/fair-comparison.json` |
| 앙상블이 최고인가? | **아니다.** AUC 는 트리보다 높지만 정확도·F1 은 LR 이 더 높다 | `reports/ensemble.json` |
| 회귀는 더 잘할 수 있나? | **없다.** RMSE 29.37 ≈ 생성 노이즈 σ=30 근사 하한 | `reports/regression.json` |
| 누수는 없는가? | 있다면 검사가 실패한다. assert 4종이 매 실행마다 재검사 | `tests/test_no_leak.py` |

> AUC 0.9505 는 예측력이 아니라 **생성식의 역산**입니다(소득–신용점수 상관 0.728). 실데이터에서 이 값이 나오면 누수를 먼저 의심해야 합니다.

---

## 2. 데이터

| 항목 | 값 |
|---|---|
| 출처 | 미션 제공 `data_gen.py` (수정 0 — sha256 기록) |
| 크기 | 10,000행 × 8열 |
| 양성(연체) | 1,201건 · 연체율 **12.01%** |
| 사용 피처 | 6개 — `age` `annual_income` `spending_score` `debt_ratio` `credit_card_count` `overdue_count_6m` |
| 타깃 | 회귀 `credit_score` · 분류 `is_overdue` |
| 분할 | 8:2 stratified, `random_state=42` → test 2,000행(양성 240) |

생성식의 실제 신호는 3개 항(소득·연체횟수·부채비율)뿐이고, `age`·`spending_score`·`credit_card_count` 는 노이즈 항입니다. 이 사실이 이후 모든 해석의 기준선이 됩니다.

`data/`·`*.csv` 는 git 추적 대상이 아닙니다(`.gitignore`). 클론 직후 테스트가 자동 생성하며, 시드가 고정이라 항상 같은 csv 가 나옵니다(sha256 은 `reports/data_facts.json`).

---

## 3. 파이프라인 구조

```
data_gen.py (미션 원본, 수정 0)
      │
      ▼
[ E0 데이터 실측 ]  연체율 · 상관 · clip 도달률
      │
      ▼
[ P2 규칙 베이스라인 ]  if-else 6규칙 · 임계 스윕 4/5/6/7 · 하한 3종
      │
      ▼
[ P3 전처리 ]  ColumnTransformer(median → StandardScaler) + Pipeline
      │        └ fit 은 train 에만 (assert 4종이 검사)
      ├──────────────┬──────────────┬──────────────┐
      ▼              ▼              ▼              ▼
[ P4 회귀 ]     [ P5 분류 ]     [ P6 앙상블 ]   [ 공정 비교 ]
Ridge/Lasso     LR(None/bal)    RF GridSearch   같은 6피처 규칙
α 0.01~100      임계 스윕       + 단일 트리     vs ML
      │              │              │              │
      └──────────────┴──────────────┴──────────────┘
                      ▼
            [ P7·P8 재현 계층 ]
   run_all → reports/*.json · figures/*.png
   record_gates → gates.json
   check_mission · cross_check_readme · pytest
```

코드는 `src/` 9모듈 + `scripts/` 5스크립트로만 구성되며 노트북은 쓰지 않습니다.

| 모듈 | 역할 |
|---|---|
| `src/rules.py` | 6규칙 점수제 · 임계 스윕 |
| `src/fair_rules.py` | ML 과 같은 6피처만 쓰는 공정 규칙 |
| `src/features.py` | 전처리 Pipeline · `IncomeBucket` |
| `src/regression.py` | Ridge/Lasso α 스윕 |
| `src/classification.py` | LR · 하한 · 비용 · 누수 검사 |
| `src/ensemble.py` | RF GridSearch · 단일 트리 비교 |
| `src/fair_comparison.py` | 공정 비교 · OOF 임계 선택 |
| `src/report.py` | 표·그림 렌더 |

---

## 4. 실행 방법

요구 사항: Python **3.10 이상**, 의존성은 scikit-learn·pandas·numpy·matplotlib(+테스트용 pytest) 뿐입니다.

```bash
git clone https://github.com/giyeop-cody/codyssey-A5-1-mission.git
cd codyssey-A5-1-mission
pip install -r requirements.txt

python scripts/run_all.py     # 전체 실행 (~80초): data/ 생성 + reports/ + figures/ 갱신
```

`run_all.py` 한 번이면 데이터 생성부터 표·그림까지 전부 끝납니다. 개별 확인은 아래 명령을 씁니다.

```bash
python scripts/record_gates.py        # 게이트 4/4 판정 → reports/gates.json
python scripts/check_mission.py       # 미션 원문 조항 + 자체 항목 점검 (미달 시 exit 1)
python scripts/cross_check_readme.py  # README 숫자를 reports/*.json 과 전수 대조
python -m pytest -q                   # 18 passed
```

---

## 5. 재현 방법

재현성은 "같은 명령이 같은 파일을 만든다"로 정의하고, 아래 4가지를 매번 검사합니다.

| 항목 | 방법 | 확인 |
|---|---|---|
| 시드 단일 출처 | `config.py` 의 `SEED=42` 하나만 사용 | `test_repo_shape.py` 가 분산된 시드 리터럴을 금지 |
| 데이터 고정 | `data_gen.py` 미수정 + csv sha256 기록 | `check_mission.py` · `reports/data_facts.json` |
| 산출물 고정 | `run_all.py` 재실행 시 `reports/*.json` 수치 필드 동일 | 숫자 드리프트 0 |
| 문서 일치 | README 의 모든 숫자를 reports 에서 재구성 | `cross_check_readme.py` 46개 전수 대조 |

검증된 환경:

| Python | scikit-learn | pandas | numpy | 결과 |
|---|---|---|---|---|
| 3.13.16 | 1.6.1 | 2.2.3 | 2.3.5 | 커밋된 reports 생성 환경 |
| 3.10.20 | 호환 최신 | – | – | run_all · 게이트 4/4 · 18 passed |
| 3.11.2 | 1.9.1 | 3.1.2 | 2.4.6 | run_all · 게이트 4/4 · 18 passed (부동소수 마지막 자리 차이만) |

`reports/data_facts.json` 의 `환경` 블록은 실행 시점의 실측값을 기록하므로 이 필드만은 환경에 따라 달라집니다. 나머지 수치 필드는 동일합니다.

---

## 6. 결과

### 6.1 베이스라인 vs ML 비교 (요구 2·3)

| 모델 | 평가 | Acc | Prec | Rec | F1 | AUC | TN,FP,FN,TP |
|---|---|---|---|---|---|---|---|
| 전원 승인(하한·다수클래스) | test 2,000 | 0.8800 | 0.0000 | 0.0000 | 0.0000 | – | 1760,0,240,0 |
| 전원 거절(하한) | test 2,000 | 0.1200 | 0.1200 | 1.0000 | 0.2143 | – | 0,1760,0,240 |
| 무작위 | test 2,000 | 0.4920 | 0.1128 | 0.4708 | 0.1820 | 0.4810 | – |
| 규칙(6규칙·임계4) | 전체 10,000 | 0.5516 | 0.2058 | 0.9559 | 0.3386 | 0.8359 | – |
| 규칙(6규칙·임계4) | test 2,000 | 0.5645 | 0.2119 | 0.9667 | 0.3476 | 0.8375 | – |
| 전원 승인(전체 10,000) | 전체 10,000 | 0.8799 | – | – | – | – | – |
| LR `class_weight=None` | test 2,000 | 0.9205 | 0.7077 | 0.5750 | 0.6345 | 0.9505 | 1703,57,102,138 |
| LR `class_weight='balanced'` | test 2,000 | 0.8785 | 0.4965 | 0.8750 | 0.6335 | 0.9505 | 1547,213,30,210 |
| LR balanced + 임계 0.30 | test 2,000 | 0.8175 | 0.3921 | 0.9458 | 0.5543 | – | 1408,352,13,227 |
| RF + GridSearch(12조합) | test 2,000 | 0.9100 | 0.7273 | 0.4000 | 0.5161 | 0.9418 | 1724,36,144,96 |
| 단일 트리 DecisionTree(6조합) | test 2,000 | 0.9115 | 0.6493 | 0.5708 | 0.6075 | 0.9201 | 1686,74,103,137 |

읽는 법 세 가지:

1. **하한이 가장 강한 기준선이다.** 규칙(0.5516) < 전원 승인(0.8799). 이 사실을 먼저 적는다.
2. **규칙의 AUC 0.8359 는 판정이 아니라 점수(0~11)의 분리력**이다. 순위는 맞고 임계가 틀렸다는 뜻이다.
3. **AUC 는 작동점과 무관하다.** LR None 과 balanced 의 AUC 가 0.9505 로 같은 이유다.

### 6.2 규칙의 임계값 스윕

| 임계 | 거절율 | Acc | Prec | Rec | F1 |
|---|---|---|---|---|---|
| 4 | 55.8% | 0.5516 | 0.2058 | 0.9559 | 0.3386 |
| 5 | 48.4% | 0.6220 | 0.2336 | 0.9417 | 0.3744 |
| 6 | 16.9% | 0.8375 | 0.3749 | 0.5287 | 0.4387 |
| 7 | 8.6% | 0.8955 | 0.5907 | 0.4230 | 0.4930 |

거절율이 acc 를 결정합니다. 전원 승인 하한(0.8799)을 넘으려면 거절 비율을 8.6% 수준까지 낮춰야 합니다. 규칙의 실패는 방향이 아니라 임계값이었습니다.

### 6.3 공정 비교 — 같은 6피처 규칙 vs ML (test 2,000)

위 표의 규칙은 `credit_score`(라벨의 파생 원천)를 읽는 비대칭 비교입니다. 아래는 ML 과 **같은 6개 입력만** 쓰는 if-else 6규칙(`src/fair_rules.py`, 점수 ≥ 4 → 거절)과 같은 test 2,000 에서 비교한 결과입니다. RF 의 임계값은 test 를 보지 않고 train 8,000 의 5-fold OOF F1 로만 골랐습니다(**0.25**).

| 모델 | Acc | Prec | Rec | F1 | AUC | TN,FP,FN,TP |
|---|---|---|---|---|---|---|
| 규칙 베이스라인(같은 6피처·임계4) | 0.8525 | 0.4014 | 0.4667 | 0.4316 | 0.8108 | 1593,167,128,112 |
| Logistic Regression(`class_weight=None`) | 0.9205 | 0.7077 | 0.5750 | 0.6345 | 0.9505 | 1703,57,102,138 |
| Random Forest 튜닝(임계 0.5) | 0.9100 | 0.7273 | 0.4000 | 0.5161 | 0.9418 | 1724,36,144,96 |
| Random Forest 튜닝(OOF 임계 0.25) | 0.9095 | 0.5913 | 0.7958 | 0.6785 | 0.9418 | 1628,132,49,191 |

**요약** — ML 모델이 같은 입력의 규칙 베이스라인 대비 **F1-Score 약 57% 향상**(0.4316→0.6785, RF·OOF 임계)이고, LR 은 약 47% 향상입니다. **AUC 약 17% 향상**(0.8108→0.9505, LR)이며 RF 는 약 16% 향상입니다. 단, RF 의 임계 이동은 Recall 을 높이고 Precision 을 낮춘 작동점 이동이며 AUC 는 바뀌지 않습니다.

### 6.4 불균형 처리와 비용 (G3)

`class_weight` None → balanced: **acc 0.9205→0.8785, FN 102→30, FP 57→213**, AUC 0.9505 불변(가중치는 순위를 바꾸지 않고 결정경계만 옮깁니다).

정확도 4.2%p 를 내주고 놓친 연체자 72명(71%)을 줄이는 대신, 건전 고객 거절이 156건 늘었습니다.

| L/C (FN 손실 / FP 손실) | None 비용 | balanced 비용 | 유리한 쪽 |
|---|---|---|---|
| 1.0 | 159 | 243 | None |
| 2.0 | 261 | 273 | None |
| **2.17** | 278 | 278 | **동일(손익분기)** |
| 3.0 | 363 | 303 | balanced |
| 5.0 | 567 | 363 | balanced |
| 10.0 | 1077 | 513 | balanced |

**손익분기(역산): L/C = 156/72 ≈ 2.17** — 연체 1건 손실이 기회손실의 2.17배를 넘으면 balanced 가 유리합니다.

**연체 확률(0~1) 출력** — 고객별 예측 확률 5건은 `reports/metrics.json` `예측확률_샘플`(피처 → 확률 → 판정 → 실제)과 `reports/analysis.md` §2 표에 있습니다.

### 6.5 회귀 — Ridge / Lasso α 스윕 (G4)

| α | Ridge RMSE | Lasso RMSE | Lasso 계수(소득/연체/부채) |
|---|---|---|---|
| 0.01 | 29.37 | 29.37 | 57.82 / −36.05 / −28.81 |
| 0.1 | 29.37 | 29.36 | 57.73 / −35.96 / −28.72 |
| 1 | 29.37 | 29.38 | 56.86 / −35.06 / −27.83 |
| 10 | 29.37 | 33.69 | 48.06 / −26.08 / −19.00 |
| 100 | 29.37 | **78.68** | **0 / 0 / 0** |

- **Ridge(α=1)**: RMSE 29.37 · MAE 23.27 · R² 0.8607 — 요구된 3개 지표를 모두 산출.
- **Lasso 첫 RMSE 29.37** — α=0.01 에서는 Ridge 와 사실상 동일합니다(Ridge 29.3667 / Lasso 29.3660).
- **Lasso α=100 은 계수 전부 0** — 규제가 모델을 평균 예측기로 만드는 지점입니다.
- 예측값 범위는 107.7 ~ 640.9 로 0~1000 요구를 만족하며 클리핑이 필요 없습니다.
- 생성 노이즈 σ=30 이므로 RMSE≈30 이 근사 하한입니다. 29.37 은 그 범위 안입니다.

### 6.6 앙상블 — RF + GridSearchCV

탐색 공간은 12조합(n_estimators [100,200] × max_depth [None,6,12] × min_samples_leaf [1,5], scoring=roc_auc)입니다. 채택 파라미터는 `max_depth=6, min_samples_leaf=5, n_estimators=200`.

| 항목 | 값 |
|---|---|
| CV best AUC | 0.9478 |
| test AUC | 0.9418 |
| CV−test 격차 | 0.0060 |
| 탐색 데이터 | train 8,000 만 (5-fold) |

앙상블이 단일 모델을 이기는지는 비교군에 따라 다릅니다.

| 비교 | AUC | Acc | F1 | 판정 |
|---|---|---|---|---|
| RF vs LR | 0.9418 < 0.9505 | 0.9100 < 0.9205 | 0.5161 < 0.6345 | RF 열세 |
| RF vs 단일 트리 | 0.9418 > 0.9201 | 0.9100 < 0.9115 | 0.5161 < 0.6075 | AUC 만 우위 |

즉 "앙상블이 낫다"는 **AUC 순위 기준 트리 대비에서만** 성립합니다. 임계 0.5 에서 RF 의 재현율이 0.4000 으로 낮기 때문입니다.

### 6.7 특징 중요도

| 피처 | 중요도 | 생성식 대응 |
|---|---|---|
| annual_income | **0.5114** | income/100 × 3 |
| overdue_count_6m | 0.2526 | overdue × 50 |
| debt_ratio | 0.1711 | debt × 100 |
| spending_score | 0.0279 | 노이즈 항 |
| age | 0.0232 | 노이즈 항 |
| credit_card_count | 0.0137 | 노이즈 항 |

importance 1위는 annual_income 0.5114 입니다. 상위 3개가 생성식 3개 항과 그대로 대응하고 나머지 3개는 낮습니다. 이는 모델이 신호를 찾은 것이 아니라 **생성 규칙을 복원**했다는 뜻입니다. 소득–신용점수 상관은 0.728 입니다.

### 6.8 누수 방지 (G2)

전처리는 `ColumnTransformer`(수치형: median 대치 → StandardScaler)와 `Pipeline` 으로 묶고, **fit 은 전부 Pipeline 안에서 train 에만** 수행합니다.

| 검사 | 내용 |
|---|---|
| assert 1 | 스케일러 통계가 train 과 일치(전체 편차 ≠ 0) |
| assert 2 | 임퓨터 통계가 train 과 일치 |
| assert 3 | 시드·분할 재현 |
| assert 4 | csv 미추적 |
| 구분력 | 의도적으로 전체에 fit 하면 검사가 실패 |

Pipeline 5-fold CV ROC-AUC 는 **0.9534 ± 0.0023** 이고, 누수 실험(전체 fit)은 AUC 0.9505 vs 0.9505 로 차이가 0.1bp 입니다. iid 분할에서는 차이가 거의 없다는 것도 측정 결과로 기록합니다. 무작위 점수 AUC 0.4810 은 지표 파이프라인 자체 점검입니다.

---

## 7. 시각 자료

**ROC 곡선 · 혼동행렬**

<img src="figures/03_roc.png" width="47%" alt="ROC 곡선"> <img src="figures/02_confusion.png" width="47%" alt="혼동행렬">

**α 계수 경로 (규제가 모델을 죽이는 지점)**

<img src="figures/01_alpha_path.png" width="70%" alt="Ridge/Lasso alpha path">

**특징 중요도 · 학습 곡선**

<img src="figures/04_importance.png" width="47%" alt="특징 중요도"> <img src="figures/05_learning_curve.png" width="47%" alt="학습 곡선">

---

## 8. 산출물 지도

```
data_gen.py          미션 원본 생성기 (수정 0)
config.py            시드·분할·α격자 단일 출처
src/                 9 모듈 (규칙·전처리·회귀·분류·앙상블·공정비교·리포트)
scripts/             5 스크립트 (run_all·record_gates·check_mission·cross_check·공정비교)
tests/               3 파일 · 18 테스트 (게이트 4 + 레포 구조 4 + 누수·검사 10)
reports/             10 JSON + analysis.md  ← 모든 숫자의 출처
figures/             5 PNG
index.html           발표 자료 (GitHub Pages)
docs/                학습맵 발췌 · 개선 기록 · 재검증 기록
```

`reports/` 의 JSON 은 손으로 고치지 않습니다. `run_all.py` 가 다시 만들고 `cross_check_readme.py` 가 README 와 대조합니다.

---

## 9. 검증과 게이트

| 게이트 | 요지 | 판정 |
|---|---|---|
| G1 하한 | 규칙이 하한보다 낮다는 사실을 병기 | PASS |
| G2 누수 방지 | assert 4종 + 구분력 + Pipeline CV | PASS |
| G3 비용 | acc 변화와 FN·FP·손익분기를 동시 표기 | PASS |
| G4 실패 노출 | Lasso α=100 계수 소멸을 표와 그림에 표시 | PASS |

| 검사 명령 | 결과 |
|---|---|
| `python scripts/check_mission.py` | 원문 27/27 · 자체 12/12 PASS |
| `python scripts/cross_check_readme.py` | 46개 전수 대조 PASS |
| `MISSION_STRICT=1 python -m pytest -q` | 18 passed (skip 0) |

---

## 10. 제약과 갭

| 요구 | 현재 | 처리 |
|---|---|---|
| 범주형 인코딩(요구 3) | 분기 구현·동작 입증(`OneHotEncoder`), 데이터에 범주형 컬럼 없음 | 생성기 수정 금지 → 명세 충돌로 기록 |
| SMOTE 또는 class_weight(요구 4) | `class_weight='balanced'` + 임계값 이동 채택 | 미션 조항이 '또는' → 충족. imblearn 0.14.2 로 SMOTE 를 별도 실측했고 효과는 사실상 동일 |
| XGBoost 또는 RF(요구 4) | RF + GridSearchCV 12조합 | '또는' 조항 충족 |
| GridSearch 프로토콜 | train 8,000 만 탐색(프로토콜 B) 채택 | 전체 탐색(프로토콜 A)은 재현용으로만 보존 |

- **imblearn·xgboost 미설치**(구현 당시 환경) 상태로 제출하며, 대체 사유를 위와 같이 명시합니다.
- 딥러닝 프레임워크는 코드·requirements 어디에도 없습니다.

---

## 11. 변경 이력

| 날짜 | 내용 |
|---|---|
| 2026-12-11 | README 재구성(목차·실행/재현 절 분리·그림 삽입) · 발표 자료 추가 |
| 2026-12-08 | 미션 정의서 6~8절 대조 표 추가 · 공정 비교를 `run_all` 에 통합 |
| 2026-10-11 | 단일 트리 비교군 추가(앙상블 판정 범위 확정) |
| 2026-10-10 | `*.csv` 전면 미추적 · 규칙 AUC 실측 반영 |
| 2026-10-07 | 하한 라벨 전도 정정(전원 승인 ↔ 전원 거절) |
| 2026-09-15 | 초기 제출물 |

상세 기록은 [`docs/evaluation-improvements.md`](docs/evaluation-improvements.md) · [`docs/independent-reverification.md`](docs/independent-reverification.md) 에 있습니다.

---

## 참고 링크

<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A5-1** — 대출을 해줘도 될지 AI가 대신 판단해주는 시스템 만들기 · 심화(Advanced) 「AI/SW 심화」 · 표데이터 ML·해석(XAI) · 80h |
| 미션 원문 (정의서) | [`A5-1/a5-1-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/a5-1-description.md) · [`A5-1-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/A5-1-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/meta.json) |
| 이 과제 연결 카드 | [`A5-1/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A5-1/` · `repos/A5-1/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A5-1/`(제출물) · `A5-1-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A5-1-studylog](https://github.com/giyeop-cody/codyssey-A5-1-studylog) 🔒 |
| 같은 과목 다른 과제 | [A5-2](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-12-08 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md) (hub 발췌 자동 생성)
