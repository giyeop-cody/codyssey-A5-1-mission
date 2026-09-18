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
| A5-1 | G1 하한 | 규칙 vs **전원거절** 하한을 함께 표기 | 규칙 acc 0.5516 < all-reject **0.8799** |
| | G2 누수 규율 | `fit`은 train에만 (assert 4종) + Pipeline CV | CV AUC 0.9534±0.0023 |
| | G3 비용 | class_weight 변경 시 acc·FN·FP·손익분기 동시 | acc **0.9205→0.8785**, FN **102→30**, FP **57→213**, L/C≈**2.17**(역산) |
| | G4 실패 노출 | Lasso α 스윕 0.01~100에서 α=100 계수 0 표시 | RMSE 29.37 → **78.68** |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A5-1-T1 | 데이터·git 규율 | `data_gen.py`(원본), `.gitignore` | `git ls-files data` 비어 있음, csv 해시 기록 | 3 | G3 | ☐ |
| A5-1-T2 | 탐색·가설 | E0 표 | 연체율 12.01%, clip 도달률 **0.00%** → 명세의 clip 가설 **기각** 문장 | 4 | T1 | ☐ |
| A5-1-T3 | 규칙 베이스라인 | `rules.py` (if-else ≥5) | acc 0.5516 + **전원거절 0.8799** 하한을 같은 표에 | 6 | T2 | ☐ |
| A5-1-T4 | 임계 스윕 | 표(4/5/6/7) | 0.5516/0.6220/0.8375/0.8955, rec 0.4230 동시 보고 | 3 | T3 | ☐ |
| A5-1-T5 | 전처리 + 누수 방어 | `features.py`, `tests/test_no_leak.py` | assert 4종 PASS + **의도로 심으면 실패** 확인. `qcut`/인코딩: 명세엔 범형 컬럼이 없음 → 그 자체를 결함으로 기록 | 10 | T2 | ☐ |
| A5-1-T6 | 회귀 α 스윕 | `regression.py` + figure | Ridge RMSE 29.37·R²0.8607 flat, Lasso α=100 계수 0 / RMSE 78.68 노출 | 8 | T5 | ☐ |
| A5-1-T7 | 분류 + 비용 | `classification.py` | class_weight None→balanced: acc 0.9205→0.8785, FN 102→30, FP 57→213, AUC 0.9505 불변, **손익분기 L/C≈2.17(역산)** | 10 | T5 | ☐ |
| A5-1-T8 | 앙상블 + GridSearch | `ensemble.py` | 12조합 ≤100, CV 0.9475 → test 0.9418, importance 소득 0.5114 > 연체 0.2526 > 부채 0.1711 | 8 | T7 | ☐ |
| A5-1-T9 | xgboost/sMOTE 경로 | `docs/01` Plan B | 미설치면 RF·class_weight로 대체 + 사유(설치됐으면 실제 사용) | 2 | G2 | ☐ |
| A5-1-T10 | 리스크·윤리 서술 | README | "라벨이 소득을 본다"(r=0.728), "역산≠예측" 2문장 | 5 | T8 | ☐ |
| A5-1-T11 | 재현·자가채점 | `check_mission.py` | 2회 실행 지표 문자열 동일 + 무작위 예측 AUC≈0.5 자기검증 | 4 | T10 | ☐ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 신호 | 대응 |
|---|---|---|
| imblearn 미설치 | ImportError | class_weight+threshold. README에 '환경 제약'(실측 사실) |
| GridSearch 폭주 | 100조합×5fold×10k | 3000건 coarse → top3만 전체. (요구 ≤100 조합) |
| 시간 초과 | P6 지연 | XGB·보너스 삭제. P3·P5 유지(채점 중심) |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

