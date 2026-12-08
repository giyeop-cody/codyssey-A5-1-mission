# A5-1 — 대출 심사 ML 파이프라인 (미션 제출물)


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A5-1** — 대출을 해줘도 될지 AI가 대신 판단해주는 시스템 만들기 · 심화(Advanced) 「AI/SW 심화」 · 표데이터 ML·해석(XAI) · 80h |
| 미션 원문 (정의서) | [`A5-1/a5-1-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/a5-1-description.md) · [`A5-1-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/a5-1-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/meta.json) |
| 이 과제 연결 카드 | [`A5-1/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A5-1/` · `repos/A5-1/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A5-1/`(제출물) · `A5-1-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A5-1-studylog](https://github.com/giyeop-cody/codyssey-A5-1-studylog) 🔒 |
| 같은 과목 다른 과제 | [A5-2](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-12-08 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 학습·계획·결정 기록: [codyssey-A5-1-studylog](https://github.com/giyeop-cody/codyssey-A5-1-studylog) 🔒 (probe·계획·결정 로그가 이 레포의 선행 문서다)
- 이 레포의 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md) (hub에서 발췌·자동 생성 — 손으로 갱신하지 않는다)
- **이 README 의 모든 숫자는 `reports/*.json` 에 있고, 그 파일은 `scripts/run_all.py` 가 만든다(손으로 채운 숫자는 없다 — `scripts/cross_check_readme.py` 가 전수 대조한다).**
- 완전한 표: [`reports/analysis.md`](reports/analysis.md)

## 실행

- **환경**: Python **3.10 이상**(3.10.20 · 3.13 에서 전 과정 실측 통과). 의존성은 `requirements.txt` — scikit-learn·pandas·numpy·matplotlib 만 쓰고(pytest 는 테스트 실행용), 딥러닝 프레임워크·imblearn·xgboost 는 쓰지 않는다.

```bash
pip install -r requirements.txt
python data_gen.py                    # 미션 원본 생성기 → ./finance_data.csv (직접 실행 시)
python scripts/run_all.py             # data/ 자동 생성 + reports/*.json(공정 비교 포함) · figures/*.png · analysis.md (실측 ~80s)
python scripts/record_gates.py        # reports/gates.json — 게이트 판정은 여기서 계산된다(사람이 선언하지 않음)
python scripts/check_mission.py       # 미션 원문 조항 + 자체 규율 자가채점 (미달 시 exit 1)
python scripts/cross_check_readme.py  # README 숫자를 reports/*.json 과 전수 대조
python -m pytest -q                   # 게이트 4 + 레포 꼴 4 + 누수·규율 10 = 18 passed
MISSION_STRICT=1 python -m pytest -q  # 제출 직전: skip 도 실패로 본다 (동일 18 passed)
```

`data/`·`*.csv` 는 git 추적 대상이 아니다(`.gitignore`). 클론 직후 `pytest` 를 돌리면 테스트가 `data/finance_data.csv` 를 자동 생성해 진행한다(시드 고정 → 항상 같은 csv, sha256 은 `reports/data_facts.json` 에 기록).

## 개요 — 이 미션의 실체는 "모델링"이 아니라 "파이프라인 규율"

시중은행 신용리스크 시나리오에서 **규칙 기반 베이스라인 → Ridge/Lasso 회귀 → 로지스틱 분류 → RandomForest 앙상블**을 하나의 파이프라인으로 만들고, 다음을 정량으로 남긴다.

1. **하한과의 정직한 비교** — 규칙(6규칙 점수제)은 acc 0.5516 로 "아무도 거절하지 않는 전원 승인"(다수클래스, 0.8799)보다 나쁘다. 이는 규칙의 무가치가 아니라 **비용함수 없는 임계값**의 대가다(임계 스윕 4→7 에서 acc 0.5516→0.8955 회복이 그 증거).
2. **누수 규율의 증명** — 스케일러·임퓨터·분할·csv 4종을 assert 로 제출하고, "전체 데이터에 fit 하면 검사에 걸린다"는 구분력까지 실측한다(누수 실험: AUC 0.9505 vs 0.9505, +0.1bp — iid 분할에서는 차이가 거의 없다는 것도 결과다).
3. **같은 데이터, 두 문제** — 회귀(credit_score)와 분류(is_overdue)에서 지표·모델·해석이 어떻게 달라지는지. Ridge RMSE 29.37 ≈ 생성 노이즈 σ=30 의 근사 하한("더 잘할 데가 없다"), 분류 AUC 0.9505 는 "예측력"이 아니라 **생성식의 역산**이다.

데이터: 미션 제공 `data_gen.py` 를 **한 글자도 수정하지 않고** 사용(sha256 기록). 10,000행 × 8열, 연체율 **12.01%**(명세 "약 10~15%" 안), credit_score 78~676(clip 상·하한 도달 0.00% — "clip 이 상관을 깎는다"는 가설은 실측으로 기각된 스터디로그 기록 참조).

## 성능 비교표 (베이스라인 vs ML — 요구 2·3)

| 모델 | 평가 | Acc | Prec | Rec | F1 | AUC | TN,FP,FN,TP |
|---|---|---|---|---|---|---|---|
| 전원 승인(하한·다수클래스) | test 2,000 | 0.8800 | 0.0000 | 0.0000 | 0.0000 | – | 1760,0,240,0 |
| 전원 거절(하한) | test 2,000 | 0.1200 | 0.1200 | 1.0000 | 0.2143 | – | 0,1760,0,240 |
| 무작위 | test 2,000 | 0.4920 | 0.1128 | 0.4708 | 0.1820 | 0.4810 | – |
| 규칙(6규칙·임계4) | 전체 10,000 | 0.5516 | 0.2058 | 0.9559 | 0.3386 | 0.8359 | – |
| 규칙(6규칙·임계4) | test 2,000 | 0.5645 | 0.2119 | 0.9667 | 0.3476 | 0.8375 | – |
| 전원 승인(다수클래스·G1 짝) | 전체 10,000 | 0.8799 | – | – | – | – | – |
| LR class_weight=None | test 2,000 | 0.9205 | 0.7077 | 0.5750 | 0.6345 | 0.9505 | 1703,57,102,138 |
| LR class_weight='balanced' | test 2,000 | 0.8785 | 0.4965 | 0.8750 | 0.6335 | 0.9505 | 1547,213,30,210 |
| LR balanced + threshold 0.30 | test 2,000 | 0.8175 | 0.3921 | 0.9458 | 0.5543 | – | 1408,352,13,227 |
| RF + GridSearch(12조합) | test 2,000 | 0.9100 | 0.7273 | 0.4000 | 0.5161 | 0.9418 | 1724,36,144,96 |
| 단일 트리 DecisionTree + GridSearch(6조합) | test 2,000 | 0.9115 | 0.6493 | 0.5708 | 0.6075 | 0.9201 | 1686,74,103,137 |

- 분할: 8:2 stratified, `random_state=42`, test 2,000(양성 240) — 규칙은 학습이 없는 모델이므로 전체 10,000 평가를 기본으로 하되, test 2,000 짝도 같이 둔다(G1 은 같은 모집단 비교: 0.5516 < 0.8799).
- **앙상블 향상 판정(평가 Q1-6, 2026-10-11 추가)** — 측정값은 세 방향으로 나뉜다:
  - **LR(단일 선형) 대비: 향상 없음.** RF AUC 0.9418 < LR 0.9505 · RF F1 0.5161 < LR 0.6345 · RF Acc 0.9100 < LR 0.9205. 이 데이터에서 앙상블은 선형 모델을 **넘지 못했다**.
  - **단일 트리(DecisionTree, 같은 프로토콜) 대비: AUC만 향상.** RF AUC 0.9418 > 트리 0.9201(+0.0217). 그러나 Acc·F1 은 **트리가 더 높다**(Acc 0.9115 vs 0.9100, F1 0.6075 vs 0.5161) — 임계 0.5 작동점에서 RF 는 재현율이 낮다(0.4000 vs 0.5708).
  - 결론: "앙상블이 단일 모델보다 낫다"는 **AUC 순위 기준 트리 대비에서만** 성립하고, 정확도·F1 과 선형 모델 대비에서는 성립하지 않는다. 향상을 주장하려면 지표와 비교군을 함께 명시해야 한다.
- **규칙의 비대칭 고지**: 규칙 판단 재료 6개에 `credit_score`(라벨의 파생 원천)가 포함된다 — "은행이 이미 보유한 점수"라는 정책 입력. ML 은 원본 6피처만 쓴다. 그래도 ML 이 acc·F1 모두 우위다.
- 임계값 스윕(전체 10,000): 임계 4→7 에서 거절율 55.8%→8.6%, acc 0.5516→0.8955(rec 0.9559→0.4230). **거절율이라는 밸브**가 acc 를 결정한다 — 전원 승인 하한(0.8799)을 넘으려면 거의 아무도 거절하지 말아야 한다는 게 이 표의 진짜 결론.
- **규칙의 AUC(0.8359/0.8375)는 판정이 아니라 점수(0~11)의 분리력** — acc 0.5516 로 하한보다 나쁜 규칙도 순위 점수로는 0.84 다(점수별 연체율 완벽 단조). 규칙의 실패는 방향이 아니라 임계값이었다는 스윕 결론의 재확인(E8-4, `reports/analysis.md` §1).

### 공정 비교 — 같은 6피처 규칙 vs ML (test 2,000)

위 표의 규칙은 `credit_score`(라벨의 파생 원천)를 읽는 비대칭 비교다. 아래는 ML 과 **같은 6개 입력만** 쓰는 if-else 6규칙(`src/fair_rules.py`, 점수 ≥ 4 → 거절)과 같은 test 2,000 에서 비교한 결과다. RF 의 임계값은 test 를 보지 않고 train 8,000 의 5-fold OOF F1 로만 골랐다(**0.25**). 출처 `reports/fair-comparison.json`(run_all 생성).

| 모델 | Acc | Prec | Rec | F1 | AUC | TN,FP,FN,TP |
|---|---|---|---|---|---|---|
| 규칙 베이스라인(같은 6피처·임계4) | 0.8525 | 0.4014 | 0.4667 | 0.4316 | 0.8108 | 1593,167,128,112 |
| Logistic Regression(class_weight=None) | 0.9205 | 0.7077 | 0.5750 | 0.6345 | 0.9505 | 1703,57,102,138 |
| Random Forest 튜닝(임계 0.5) | 0.9100 | 0.7273 | 0.4000 | 0.5161 | 0.9418 | 1724,36,144,96 |
| Random Forest 튜닝(OOF 임계 0.25) | 0.9095 | 0.5913 | 0.7958 | 0.6785 | 0.9418 | 1628,132,49,191 |

**요약** — ML 모델이 같은 입력의 규칙 베이스라인 대비 **F1-Score 약 57% 향상**(0.4316→0.6785, RF·OOF 임계; LR 은 약 47%), **AUC 약 17% 향상**(0.8108→0.9505, LR; RF 는 약 16%). Lasso 는 α=1 에서 생성식에 없는 노이즈 피처 3개(age·spending_score·credit_card_count)의 가중치를 0 으로 만들어 제거한다(아래 회귀 절). 단, RF 임계 이동은 Recall 을 사고 Precision 을 내준 작동점 이동이며 AUC 는 바뀌지 않는다 — 모든 지표의 우위를 주장하지 않는다.

### 불균형 처리와 비용 (G3)

class_weight None → balanced: **acc 0.9205→0.8785, FN 102→30, FP 57→213**, AUC 0.9505 불변(4자리 — 가중치는 순위를 안 바꾸고 결정경계만 옮긴다). 임계값 0.5→0.30 이동은 같은 곡선 위의 작동점 이동이다(1408,352,13,227).

정확도 4.2%p 로 놓친 연체자 72명(71%)을 구매하고 건전 고객 거절 156건을 추가했다.

**연체 확률(0~1) 출력** (미션 최종결과물 3): 고객별 예측 확률 샘플 5건은 `reports/metrics.json` `예측확률_샘플`(피처 → 확률 → 판정 → 실제)과 `reports/analysis.md` §2 표에 있다 — 확률이 0~1 로 나오고 판정(0.5)·실제가 나란히 보인다. **손익분기(역산): L/C = 156/72 ≈ 2.17** — FN 1건 손실이 FP 1건 기회손실의 2.17배 이상이면 balanced 채택. 비용 시나리오(L=C 기준, `reports/metrics.json` 비용 블록): L/C=1 → None(159 vs 243), L/C=2.17 → 동일(손익분기), L/C≥3 → balanced.

### 회귀 — Ridge/Lasso α 스윕 (G4, 요구 4-회귀)

| α | Ridge RMSE | Lasso RMSE | Lasso 계수(소득/연체/부채) |
|---|---|---|---|
| 0.01 | 29.37 | 29.37 | 57.82 / −36.05 / −28.81 |
| 0.1 | 29.37 | 29.36 | 57.73 / −35.96 / −28.72 |
| 1 | 29.37 | 29.38 | 56.86 / −35.06 / −27.83 |
| 10 | 29.37 | 33.69 | 48.06 / −26.08 / −19.00 |
| 100 | 29.37 | **78.68** | **0 / 0 / 0** |

- Ridge(α=1) vs Lasso(α=0.01) 비교표: RMSE **29.3667 / 29.3660** · MAE **23.2739 / 23.2735** · R² **0.8607 / 0.8607** — 사실상 동일. ⚠ 정정(2026-10-10 검증): 이전 문장 "6피처가 모두 유효신호라 α=100 전까지 L1 이 0으로 만들 항이 없다"는 **틀렸다** — 생성식에 없는 노이즈 피처 3개(age·spending_score·credit_card_count)는 Lasso 가 **α=1 에서 이미 계수 0** 으로 만든다(`reports/alpha_sweep.csv`). 실제 유효 피처는 3개(annual_income·debt_ratio·overdue_count_6m)이고, 이 3개는 α=10 까지 살아남다가 α=100 에서 전부 0 이 된다. 전체 표는 `reports/analysis.md` §4.
- 분할: 8:2 무계층(random_state 42) — 연속 타깃은 stratify 대상이 아니고, 명세의 'stratified 권장'은 불균형 분류(is_overdue 12%)를 겨냥(분류 파이프라인은 stratify 적용).
- Ridge(α=1): **RMSE 29.37 · MAE 23.27 · R² 0.8607** (요구 "RMSE/MAE/R² 중 2개 이상" → 3개 전부). 예측값 범위 **107.7 ~ 640.9** — 미션 최종결과물 2의 "0~1000 범위의 신용 점수 예측값" 준수(클리핑 불필요, 샘플 표는 `reports/analysis.md` §4). Ridge 는 5개 α에서 RMSE 불변 — "규제에 강한" 이유는 피처가 6개뿐인 희소 문제가 아니기 때문.
- Lasso α=100: **계수 전부 0**(평균만 쓰는 모델) → RMSE 78.68. 규제가 모델을 죽이는 지점을 그래프([`figures/01_alpha_path.png`](figures/01_alpha_path.png))에서 지우지 않는다.
- 근사 하한: 생성 노이즈 σ=30 → RMSE≈30 근처가 최적. **29.37 ≈ 근사 하한**(표본 변동 범위 안) — "더 잘할 데가 없다"를 숫자로 말한다. 엄밀한 하한이 아니라 근사다(2026-10-11 정정: '이론 하한' → '근사 하한').

### 앙상블 — RF + GridSearchCV (요구 4-앙상블)

- 탐색: RandomForestClassifier, **12조합**(n_estimators [100,200] × max_depth [None,6,12] × min_samples_leaf [1,5] — 미션 권고 ≤100 준수), scoring=roc_auc.
- **채택 프로토콜 B(탐색은 train 8,000만, 5-fold)**: CV best **0.9478** → test AUC **0.9418**(격차 0.0060). 비교표 RF 행은 Acc **0.9100** · Prec 0.7273 · Rec 0.4000 · F1 **0.5161**(기본 임계 0.5 기준 — LR balanced 와 같은 '보수적 작동점' 패턴: AUC 는 순위, Acc/F1 은 작동점의 값).
- 프로토콜 A(스터디로그 probe E5 재현 — 전체 10,000 탐색·cv=3): CV best 0.9475 → test AUC 0.9418. 탐색에 test 를 포함시키는 건 하이퍼파라미터 선택의 누수라 원칙적으로 B 를 채택했다. 이번 경우 두 프로토콜이 같은 파라미터({max_depth 6, min_samples_leaf 5, n_estimators 200})를 골라 결과가 우연히 같다 — "차이가 없다"도 측정된 사실로 기록한다.

**특징중요도 해석 3줄** ([`figures/04_importance.png`](figures/04_importance.png)) — annual_income 0.5114 > overdue_count_6m 0.2526 > debt_ratio 0.1711 > spending_score 0.0279 > age 0.0232 > credit_card_count 0.0137:

1. 상위 3개(annual_income, overdue_count_6m, debt_ratio)는 라벨 생성식의 3개 항(income/100×3, overdue×50, debt×100)과 그대로 대응한다 — 모델이 '발견'한 게 아니라 생성 규칙을 '복원'한 것이다.
2. 생성식에 없는 spending_score·age·credit_card_count 는 중요도가 크게 낮다(노이즈 항) — 트리가 노이즈를 신호로 착각하지 않았다는 뜻에서만 의미가 있다.
3. 따라서 AUC 0.95는 예측력이 아니라 **'라벨이 소득을 본다'**(소득-점수 상관 0.728)는 생성 구조의 역산 성공이다. 역산≠예측: 실데이터에서 이 숫자가 나오면 오히려 누수를 의심해야 한다.

### 누수 규율 (G2, 요구 3)

- 전처리는 `ColumnTransformer`(수치형: median 대치 → StandardScaler) + `Pipeline` 로 모듈화. **fit 은 전부 Pipeline 안에서 train 에만** — 이를 주장이 아니라 `tests/test_no_leak.py` 의 assert 4종(스케일러·임퓨터 통계 / 시드·분할 재현 / csv 미추적)이 산 채로 검사하고, "의도로 전체에 fit 하면 검사가 실패한다"는 구분력까지 확인한다.
- Pipeline 5-fold CV ROC-AUC = **0.9534 ± 0.0023**(fold 별 0.9511~0.9573) — 접기마다 전처리는 그 접기의 train 에만 fit.
- 무작위 점수 AUC 0.4810(기대 ≈0.5) — 지표 파이프라인의 자기검증.

### 보너스 3종

1. **Custom Transformer** — `IncomeBucket`(소득 q-분위 버킷): 경계가 train 분위수로만 만들어짐을 실측(train 경계 [3657.75, 4998.0, 6346.0] ≠ 전체 경계 [3657.0, 4992.0, 6351.25]). 모델 입력엔 넣지 않는다(라벨 생성식 지배 피처의 재주입은 '임의 수정'과 같은 해석 위험 — 스터디로그 결정 1).
2. **모듈화** — 전 과정이 `src/` 9모듈 + `scripts/` 5스크립트로 분리(.py 만으로 재현, 노트북 없음).
3. **Learning Curve** ([`figures/05_learning_curve.png`](figures/05_learning_curve.png)) — LR 갭 0.0005(train·valid 사실상 동일 → 편향 지배), RF 갭 0.0185(트리의 분산이 작게 존재). 두 곡선 다 완만히 상승 중.

## 재현성

- 시드 42 단일 출처(`config.py`), data_gen.py·finance_data.csv sha256 기록(`reports/data_facts.json`), `run_all.py` 재실행 시 reports/*.json 이 바이트 단위로 동일(숫자 드리프트 0).
  - 잣대 명확화(10-10 검증): 바이트 동일은 **수치 필드** 기준. `data_facts.json` 의 `환경` 블록은 실측 환경을 기록하므로 비수치 필드(imblearn 유무·python 패치 버전)는 환경 따라 다를 수 있다(이 커밋 환경=imblearn 미설치 false · 10-10 커밋은 설치 환경이라 true — 두 시점 모두 제약 섹션에 기록).
- 환경: 커밋된 reports 는 python 3.13 / scikit-learn 1.6.1 / numpy 2.3.5 / pandas 2.2.3 에서 생성. Python 3.10.20(최신 호환 라이브러리)과 Python 3.13 + scikit-learn 1.9 / pandas 3.1 에서도 run_all·게이트·pytest 가 통과하고 수치가 같았다(2026-12-08, 차이는 부동소수 마지막 자리뿐).

## 제약 (환경 실측, 숨기지 않는다)

- **imblearn(SMOTE) 미설치·xgboost 미설치**(미션 구현 당시 실측) → 불균형은 `class_weight='balanced'`+임계값 이동으로, 부스팅은 RandomForest로 대체. 미션 조항이 '또는' 이라 요구는 충족되며, 대체 사유를 이렇게 명시한다. (이후 스터디로그 E8-3 에서 imblearn 0.14.2 를 설치해 SMOTE 를 실측했다 — class_weight balanced 와 효과 사실상 동일·확률 보정은 둘 다 깨짐. 미션 산출물은 의존성 없는 class_weight 를 유지한다.)
- **범주형 인코딩 충돌**: 명세는 "범주형 변수는 인코딩"을 요구하지만 미션 생성기는 수치 6열만 만든다. `build_preprocessor` 의 범주형 분기는 존재하고 합성 데이터로 동작을 입증하지만(`tests/test_no_leak.py`), 이 데이터에서는 활성 분기가 아니다 — 명세 결함으로 기록한다.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| 범주형 변수 인코딩(요구 3) | 분기 구현+동작 입증, 데이터에 범주형 컬럼 없음 | 데이터 자체가 결함(생성기 수정 금지) | 갭으로 기록만 |
| SMOTE 또는 class_weight(요구 4) | class_weight='balanced' 채택(+임계값 이동) | 없음 — E8-3 에서 SMOTE 실측으로 효과 동일 확인(imblearn 0.14.2) | 충족(산출물은 class_weight 유지·의존성 0) |
| XGBoost 또는 RF(요구 4) | RF + GridSearchCV 12조합 | 없음('또는' 조항) | — |
| 스터디로그 07 가이드의 하한 표 | **라벨 전도 정정**: 가이드의 "전원 승인" 행이 실제로는 전원 거절(1예측)의 숫자였다 — 이 레포는 전원 승인=0예측(0.8799)·전원 거절=1예측(0.1201)으로 바로잡음(2026-10-07 재검증 발견, 학습맵 G1 표기 "전원거절 0.8799"도 같은 전도). 숫자 정정 3건도 동일(f1 0.2143·혼동 1760·test acc 0.8800) | 없음 — 게이트 판정·비교 불변 | studylog E7 정정 기록 |
| probe E5 의 GridSearch 프로토콜 | 전체 데이터 탐색(누수 소지) → train 만 탐색으로 수정(B), probe 프로토콜은 A 로 재현 보존 | 없음 | 아래 상태 참조 |

## 상태 (2026-12-08)

- **미션 갱신 대조(2026-12-08)**: 정의서 6~8절 추가분을 대조해 아래 '미션 갱신 조건 대조' 표로 정리했다. 다른 과제용 검증 파일 4종(torch 등이 든 `requirements-verification-lock.txt`·`requirements-macos-intel.txt`·`docs/reproduce-verification.md`·`docs/15-current-platform-verification.md`)은 A5-1 과 무관해 이 레포에서 빼고 스터디로그에 둔다. 공정 비교(`fair-comparison.json`)를 `run_all.py` 에 통합하고 README 비교표·향상률 요약에 반영했다(cross_check 대조 확대). 숫자·게이트 불변(4/4).
- 현재 검사: 게이트 **4/4 PASS** · `check_mission.py` 원문·자체 전부 PASS · `cross_check_readme.py` 전수 대조 PASS · `MISSION_STRICT=1 pytest` **18 passed**
- 구성: `data_gen.py`(미션 원본) + `config.py` + `src/` 9모듈 + `scripts/` 5종 + `tests/` 3종 · 산출물 `reports/` 10종 · `figures/` 5장
- **공식 완료는 미확인**: 여기 적힌 '통과'는 이 레포의 코드와 자체 검사 결과이고, Codyssey 공식 평가 결과는 이 레포가 접근할 수 없다.

### 이전 기록 (2026-10-10)

- **리스크 해소(2026-10-10 후속)**: ① `reports/*.csv` 2종 untrack — '*.csv 업로드 금지' 를 문자 그대로 충족하도록 `.gitignore`·assert(discipline)·`test_no_leak`·`check_mission` 을 '추적 csv 0' 으로 tightened(비교표는 run_all 이 재생성, 클론에서는 conftest bootstrap 이 재생성). ② 비교표 RF 행에 Acc/Prec/Rec/F1 실측 채움(0.9100/0.7273/0.4000/0.5161) — cross_check 대조 30→34. 숫자·게이트 불변(4/4).
- **후속 정정(2026-10-10, A5-1 과제 검증·해소 세션)**: 산출물 `reports/` 종 수 표기 9→8(실측) · 재현성 절 바이트 동일 잣대 명확화(환경 블록은 실측 기록) · `docs/learning-map.md` 발췌 재생성(허브 보드 10-10 갱신분 T9·T11 반영 — cross 28/28→30/30 표기 해소). 숫자·게이트 불변.
- **보강(2026-10-10, 원문 대조 재검증)**: 비교표의 규칙 AUC 를 '–' 에서 실측값(전체 0.8359·test 0.8375, 점수 0~11 을 스코어로)으로 채웠다 — 원문 최종결과물 1 '비교표(Accuracy, F1-Score, AUC)' 의 완전 충족(E8-4). rules·classification·report·cross_check(28→30 대조) 반영, run_all 2회 바이트 동일 재확인.
- **재검증 정정(2026-10-07)**: 하한 라벨 전도(전원 승인↔전원 거절) 발견·수정 — 숫자·게이트 판정은 불변(독립 재계산으로 전 수치 확인). `data_gen.py` 는 미션 설명서 코드블록과 **바이트 완전일치**(재생성 csv sha256 동일)도 이때 실증.
- 게이트 **4/4 PASS**(`reports/gates.json`: G1 하한 동시 표기 · G2 누수 규율+Pipeline CV · G3 비용 동시 표기 · G4 Lasso 실패 노출) — 판정은 `scripts/record_gates.py` 가 reports 에서 계산
- 자가채점 `scripts/check_mission.py` 원문·자체 전부 PASS · `cross_check_readme.py` 전수 대조 PASS · `pytest` **18 passed**(MISSION_STRICT 모드 포함 동일, skip 0)
- 학습맵 태스크 A5-1-T1~T11 ☑(태스크 보드는 허브 `docs/03-task-board.md`, 이 레포 `docs/learning-map.md` 는 발췌본 — 2026-10-07 허브 보드 갱신 후 `gen_mission_repos.py --print-map` 으로 재생성, 손으로 갱신하지 않는다)
- 구현: `data_gen.py`(미션 원본) + `config.py` + `src/` 7모듈 + `tests/` 2종 + `scripts/` 4종 · 산출물 `reports/` 8종 · `figures/` 5장
- **공식 완료는 미확인**: 여기 적힌 '통과'는 이 레포의 코드와 자체 검사 결과이고, Codyssey 공식 평가 결과는 이 레포가 접근할 수 없다.

## 규칙

1. 리포트에 적는 숫자는 이 레포가 실행해 만든 파일에서만 복사한다.
2. 명세 최소치 미달은 감추지 않고 위 갭 표로 남긴다.
3. `git status`에 데이터(csv·원본 이미지)가 보이면 즉시 `.gitignore`로 보낸다.


## 평가 항목 대조 후 개선 (2026-10-11)

구현 보완과 재실행 결과는 [개선 기록](docs/evaluation-improvements.md)에, 문항별 재검증은 [독립 재검증 기록](docs/independent-reverification.md)에 정리했다. 관측 한계를 성공 수치로 바꾸지 않는다.

## 미션 갱신(2026-12-08) 조건 대조

미션 정의서에 6~8절(개발 환경·제약 사항·결과 예시)이 추가되어 다시 대조했다.

| 갱신 조항 | 이 레포 | 근거 |
|---|---|---|
| 6. Python 3.10 이상 | 충족 — 3.10.20 · 3.13 에서 run_all·게이트 4/4·pytest 18 passed | `requirements.txt` 머리 주석 · 위 '실행' |
| 7. 필수 라이브러리 Scikit-learn·Pandas·NumPy·Matplotlib 만 | 충족 — 코드 import 는 이 4개(+표준 라이브러리, 테스트용 pytest) | `scripts/check_mission.py` 가 import·requirements 를 검사 |
| 7. 선택 허용 imblearn/XGBoost 는 버전 명시 | 해당 없음 — 사용하지 않음(class_weight·RF 로 대체) | `requirements.txt` 주석 |
| 7. 외부 데이터 금지 | 충족 — 미션 `data_gen.py` 원본만 사용(sha256 기록) | `reports/data_facts.json` |
| 7. 기능 단위 커밋 | 충족 — 데이터·규칙·전처리·회귀·분류·앙상블·재현·문서 단위 커밋(`feat: P0`~`P8`, `docs:`) | `git log` |
| 7. 딥러닝 프레임워크 미사용 | 충족 — 다른 과제용 검증 lock 파일(torch 포함)을 이 레포에서 제거, 레포 내 어떤 requirements 에도 없음 | `check_mission.py` |
| 8. 비교표(Accuracy·F1·AUC·Recall) · README 향상률 요약 | 충족 — 위 성능 비교표·공정 비교표와 요약 문장 | 위 '공정 비교' |
