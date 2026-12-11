# A5-1 평가 항목에 맞춘 산출물 개선

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 18 passed, 2 warnings in 4.22s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q1-06, Q3-03 — 조건부 성능 개선

**문항 Q1-06**: 앙상블 모델(Random Forest 또는 HistGradientBoosting)이 GridSearchCV로 튜닝되어 있고, 단일 모델 대비 성능 향상이 수치로 입증되어 있는가?

**문항 Q3-03**: 앙상블 기법(Random Forest/Boosting)이 단일 모델의 편향이나 분산을 줄이는 원리는 무엇이며, 실제 성능 결과에서 이 효과를 어떻게 확인했는가?

**수정 후 답변**: RF 임계값을 test에서 고르지 않고 train 8,000행의 5-fold OOF F1으로 .25를 선택했다. 같은 test 2,000행에서 F1 .5161→.6785, recall .4000→.7958로 개선됐다. precision .7273→.5913, accuracy .9100→.9095의 비용도 기록하며 AUC .94176은 동일하다. AUC 는 임계값과 무관하게 동일하다.

**근거**: [scripts/evaluate_fair_comparison.py](../scripts/evaluate_fair_comparison.py) · [reports/fair-comparison.json](../reports/fair-comparison.json)

## Q1-02 — 공정 비교 보강

**문항 Q1-02**: 규칙 기반 베이스라인이 5개 이상의 if-else 규칙으로 구현되어 있고, ML 모델과 성능 비교표(Accuracy, F1-Score, AUC)가 정량적으로 제시되어 있는가?

**수정 후 답변**: credit_score를 읽지 않는 6규칙 fair_rules를 추가해 ML과 동일한 6피처·동일 test 분할에서 비교했다. 규칙 F1 .4316/AUC .81079, RF OOF 임계 F1 .6785/AUC .94176이다. 기존 비대칭 규칙 비교는 역사 기록으로 구분한다.

**근거**: [src/fair_rules.py](../src/fair_rules.py) · [scripts/evaluate_fair_comparison.py](../scripts/evaluate_fair_comparison.py) · [reports/fair-comparison.json](../reports/fair-comparison.json)
