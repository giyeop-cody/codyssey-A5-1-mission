# A5-1 미션 학습 맵 — 대출 심사 ML 파이프라인

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A5-1-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**

## 1. 단계 (시간·산출물·Done)

| 단계 | 시간 | 산출물 | Done |
|---|---|---|---|
| P0 데이터·Git 규율 | 5h | data_gen(원본), .gitignore, config.py | `git ls-files data` 비어있음 |
| P1 탐색·가설 | 6h | E0 표(연체율·상관·clip 도달률) | "라벨이 소득을 본다" 문장 |
| P2 규칙 베이스라인 | 8h | rules.py + 하한 3종 | 4지표 × 6모델 표 |
| P3 Pipeline·누수테스트 | 12h | features.py, tests/test_no_leak.py | assert 4종 통과 |
| P4 회귀 | 10h | α 스윕(계수+RMSE 한 Figure) | Lasso α=100 실패가 보이게 |
| P5 분류 | 12h | LR Ablation, confusion, ROC(값 각인) | 0.8785 / AUC 0.9505 재현 (test n=2,000·seed 42) |
| P6 앙상블 | 10h | RF + GridSearch(12), importance+3줄 | CV 0.9475 / test 0.9418 |
| P7 보고서·리스크 | 8h | README(비교표·비용·누수근거·제약) | '역산≠예측' 문장 포함 |
| P8 리팩·재현·자가채점 | 5h | run_all.py, check_mission.py | ALL PASS |
| (보너스) Learning Curve | 4h | curve 2종 | 편향/분산 문장 |

## 2. 통과 게이트 — 이 숫자가 나오면 끝

| 미션 | 게이트 | 통과 조건(측정) | 근거 실측값 |
|---|---|---|---|
| A5-1 | G1 하한 | 규칙 vs **전원 승인(다수클래스)** 하한을 함께 표기 | 규칙 acc 0.5516 < 전원 승인 **0.8799** PASS — mission:reports/gates.json (전원 거절=1예측은 0.1201. 종전 '전원거절 0.8799'는 라벨 전도 — 10-07 정정) |
| | G2 누수 규율 | `fit`은 train에만 (assert 4종) + Pipeline CV | CV AUC **0.9534±0.0023** PASS — mission:reports/gates.json (누수 assert 4종 + 의도누수 탐지) |
| | G3 비용 | class_weight 변경 시 acc·FN·FP·손익분기 동시 | acc **0.9205→0.8785**, FN **102→30**, FP **57→213**, L/C≈**2.17**(역산) PASS — mission:reports/gates.json |
| | G4 실패 노출 | Lasso α 스윕 0.01~100에서 α=100 계수 0 표시 | RMSE 29.37 → **78.68**(α=100 계수 전부 0) PASS — mission:reports/gates.json |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A5-1-T1 | 데이터·git 규율 | `data_gen.py`(원본), `.gitignore` | **실측**: `git ls-files data` 빈 ✓ · data_gen.py 가 미션 설명서 코드블록과 **바이트 완전일치**(재생성 csv sha256 동일) · 해시 `reports/data_facts.json` 기록 | 3 | G3 | ☑ |
| A5-1-T2 | 탐색·가설 | E0 표 | **실측**: 연체율 **12.01%**(명세 10~15% 안) · clip 도달률 **0.00%**(max 676) → clip 가설 **기각** 문장 수록 · 라벨 문턱 292점·조건부 연체율 0.8039(생성기 0.8) | 4 | T1 | ☑ |
| A5-1-T3 | 규칙 베이스라인 | `rules.py` (if-else ≥5) | **실측**: 규칙 6개(점수제·임계4) acc **0.5516** + **전원 승인(다수클래스) 0.8799** 하한을 같은 표에(전원 거절=1예측 0.1201 — 종전 '전원거절 0.8799'는 라벨 전도, 10-07 정정) | 6 | T2 | ☑ |
| A5-1-T4 | 임계 스윕 | 표(4/5/6/7) | **실측**: 0.5516/0.6220/0.8375/0.8955(거절율 55.8→8.6%) · rec 0.9559→0.4230 동시 보고 — `reports/metrics.json` 규칙.스윕 | 3 | T3 | ☑ |
| A5-1-T5 | 전처리 + 누수 방어 | `features.py`, `tests/test_no_leak.py` | **실측**: assert 4종 PASS + 의도 누수 탐지 ✓(전체 fit 스케일러가 검사1에 걸림) · IncomeBucket 경계 train≠전체(파생변수 규율 실증) · 범주형 컬럼 없음을 결함으로 기록(README 갭 표) | 10 | T2 | ☑ |
| A5-1-T6 | 회귀 α 스윕 | `regression.py` + figure | **실측**: Ridge RMSE 29.37·R² 0.8607(5개 α 불변), Lasso α=100 계수 전부 0 / RMSE 78.68 노출 · 예측값 범위 107.7~640.9(0~1000 준수) | 8 | T5 | ☑ |
| A5-1-T7 | 분류 + 비용 | `classification.py` | **실측**: class_weight None→balanced: acc 0.9205→0.8785, FN 102→30, FP 57→213, AUC 0.9505 불변(4자리) · **손익분기 L/C=156/72≈2.17(역산)** · confusion·ROC 그림 값 각인 | 10 | T5 | ☑ |
| A5-1-T8 | 앙상블 + GridSearch | `ensemble.py` | **실측**: 12조합 ≤100 · **채택 B(train만 탐색·cv5)** CV 0.9478→test 0.9418 · A(probe 프로토콜 재현) CV 0.9475→test 0.9418 · importance 소득 0.5114 > 연체 0.2526 > 부채 0.1711 | 8 | T7 | ☑ |
| A5-1-T9 | xgboost/sMOTE 경로 | `docs/01` Plan B | **실측**: imblearn·xgboost 미설치 → RF·class_weight+임계값 이동으로 대체 + 사유 README 제약에 명시 (10-10 E8-3: imblearn 0.14.2 설치 후 SMOTE 실측 — class_weight balanced 와 효과 사실상 동일 확인, 산출물은 의존성 0 유지) | 2 | G2 | ☑ |
| A5-1-T10 | 리스크·윤리 서술 | README | **실측**: "라벨이 소득을 본다"(r=0.728)·"역산≠예측" 문장 수록 + 비용 비대칭(FN=손실·FP=기회손실) 시나리오 표 | 5 | T8 | ☑ |
| A5-1-T11 | 재현·자가채점 | `check_mission.py` | **실측**: run_all 2회 reports 바이트 동일 · 무작위 AUC 0.4810(≈0.5) 자기검증 ✓ · `check_mission.py` 원문 24/24·자체 11/11 · `cross_check_readme.py` 34/34(10-10 규칙 AUC 2건 + RF 4지표 대조 추가) · pytest 18 passed(STRICT 포함) | 4 | T10 | ☑ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 신호 | 대응 |
|---|---|---|
| imblearn 미설치 | ImportError | class_weight+threshold. README에 '환경 제약'(실측 사실) |
| GridSearch 폭주 | 100조합×5fold×10k | 3000건 coarse → top3만 전체. (요구 ≤100 조합) |
| '임의 수정' 오해 | 파생변수 | Transformer + csv 불변 테스트로 증명 |
| 지표가 뻔히 좋음 | AUC 0.95(CV 5폴드 0.9475 / test 0.9418) | '생성식 역산' 서술 + 피처 제거 민감도 표 |
| 시간 초과 | P6 지연 | XGB·보너스 삭제. P3·P5 유지(채점 중심) |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

