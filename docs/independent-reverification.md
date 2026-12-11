# A5-1 원문 문항별 최종 재검증 (2026-10-11)

18 tests 통과. 원문의 데이터 생성 코드를 임시 디렉터리에서 그대로 실행한 CSV가 현 데이터와 바이트 단위로 일치했다. train-only 전처리와 동일 6피처/동일 test 비교 경로를 코드 및 tests로 확인했다. 역사적 전체데이터 탐색 프로토콜 A는 누수 시연이며 채택 성능은 train-only B다. 새로운 unseen 데이터 일반화는 검증하지 않았다.

> 이 기록은 2026-10-11~12 에 커밋·푸시되었다(`05c82db`·`f406652`·`e6b89c3`). 블로킹 이슈는 없다(`reports/independent-reverification.json` `blocking_issues: []`). 미션 갱신(6~8절) 대조는 README '미션 갱신(2026-12-08) 조건 대조' 참조.

## Q1-01

**문항**: data\_gen.py를 실행하여 finance\_data.csv(10,000건)가 정상 생성되는가?

**답변**: 18 tests 통과. 원문의 데이터 생성 코드를 임시 디렉터리에서 그대로 실행한 CSV가 현 데이터와 바이트 단위로 일치했다. train-only 전처리와 동일 6피처/동일 test 비교 경로를 코드 및 tests로 확인했다. 역사적 전체데이터 탐색 프로토콜 A는 누수 시연이며 채택 성능은 train-only B다. 새로운 unseen 데이터 일반화는 검증하지 않았다.

## Q1-02

**문항**: 규칙 기반 베이스라인이 5개 이상의 if-else 규칙으로 구현되어 있고, ML 모델과 성능 비교표(Accuracy, F1-Score, AUC)가 정량적으로 제시되어 있는가?

**답변**: credit_score를 읽지 않는 6규칙 fair_rules를 추가해 ML과 동일한 6피처·동일 test 분할에서 비교했다. 규칙 F1 .4316/AUC .81079, RF OOF 임계 F1 .6785/AUC .94176이다. 기존 비대칭 규칙 비교는 역사 기록으로 구분한다.

## Q1-03

**문항**: Scikit-learn의 Pipeline 또는 ColumnTransformer로 전처리가 모듈화되어 있고, fit/predict 실행 시 에러 없이 동작하는가?

**답변**: build_preprocessor는 수치형 median→StandardScaler, 선택 범주형 most_frequent→OneHot을 ColumnTransformer로 묶어 모델 Pipeline 안에서 fit한다. 코드와 저장된 실행/누수 검사 결과를 확인했으며 이번 문서 작성에서 재학습한 결과는 아니다.

## Q1-04

**문항**: 불균형 처리(class\_weight='balanced' 또는 SMOTE) 적용 후, 분류 모델의 Confusion Matrix와 ROC-AUC 곡선이 시각화되어 있는가?

**답변**: LR의 class_weight=None과 balanced를 비교하고 혼동행렬·ROC 시각화를 제공한다. balanced는 FN 102→30, FP 57→213으로 바뀌며 AUC는 약 0.9505로 비슷하다. 이 제출물은 SMOTE의 적용 결과가 아니다.

## Q1-05

**문항**: Ridge/Lasso 모델에 Alpha 값 변화(0.01~100)에 따른 계수 변화 그래프가 있고, RMSE/MAE/R² 중 2개 이상이 측정되어 있는가?

**답변**: alpha=[0.01,0.1,1,10,100]에서 Ridge/Lasso 계수 곡선과 RMSE/MAE/R²를 기록한다. Ridge α=1은 RMSE 29.3667·MAE 23.2739·R² 0.8607이고, Lasso α=100은 전 계수 0·RMSE 78.6785다.

## Q1-06

**문항**: 앙상블 모델(Random Forest 또는 HistGradientBoosting)이 GridSearchCV로 튜닝되어 있고, 단일 모델 대비 성능 향상이 수치로 입증되어 있는가?

**답변**: RF 임계값을 test에서 고르지 않고 train 8,000행의 5-fold OOF F1으로 .25를 선택했다. 같은 test 2,000행에서 F1 .5161→.6785, recall .4000→.7958로 개선됐다. precision .7273→.5913, accuracy .9100→.9095의 비용도 기록하며 AUC .94176은 동일하다. AUC 는 임계값과 무관하게 동일하다.

## Q1-07

**문항**: README.md에 프로젝트 개요, 실행 방법, 성능 비교 리포트가 포함되어 있고, requirements.txt가 존재하는가?

**답변**: README에 개요·설치/실행·모델/비용 비교와 갭이 있으며 requirements.txt가 있다. 숫자는 커밋된 reports에 연결된다. 이번 문서 작업에서 환경 설치·전체 실험 재실행은 수행하지 않았다.

## Q2-01

**문항**: 전처리→학습→평가 흐름을 어떤 구조로 분리했는지 설명해 주세요. 각 모듈/셀/함수의 역할과 흐름을 코드를 보며 설명할 수 있는가?

**답변**: data_gen은 합성 데이터, features는 전처리, classification은 LR/불균형/누수 검사, regression은 Ridge/Lasso, ensemble은 탐색·트리 비교, report/scripts는 표와 그림을 맡는다. _common의 분할을 공유하여 비교 조건을 맞춘다.

## Q2-02

**문항**: 데이터 누수(Data Leakage) 방지를 위해 전처리 기준(fit)을 어디서 수행했는지, 해당 코드를 직접 가리키며 설명할 수 있는가?

**답변**: clf_split/reg_split 후 Pipeline.fit(Xtr,ytr)에서만 대치·스케일 기준을 학습한다. GridSearchCV도 train만 받고 각 fold 내부에서 전처리한다. 통계 검사는 scaler/imputer가 train 통계와 일치함을 확인하고 전체 데이터 fit 위반을 탐지한다. 전체 데이터 CV 프로토콜 A는 과거 대조로 별도 표시한다.

## Q2-03

**문항**: 회귀 모델과 분류 모델을 동시에 다루는 구조에서, 공통 전처리와 개별 모델링을 어떻게 설계했는지 설명할 수 있는가?

**답변**: 동일한 6개 FEATURES와 build_preprocessor를 공유하되 분류 타깃 is_overdue와 회귀 타깃 credit_score를 분리한다. 분류는 층화 분할, 회귀는 비층화 분할이다. credit_score는 생성 라벨의 직접 재료이므로 ML 입력에 넣지 않는다.

## Q3-01

**문항**: 이 문제에서 Accuracy 대신 F1-Score와 AUC를 평가지표로 선택한 이유는 무엇이며, 불균형 데이터에서 Accuracy가 왜 부적절한지 구체적인 수치로 설명할 수 있는가?

**답변**: test의 연체 고객은 240/2,000=12%라 전원 정상 예측도 Accuracy 88%지만 연체 Recall/F1은 0이다. F1은 precision/recall의 절충, AUC는 확률 순위를 보므로 Accuracy와 함께 평가한다. AUC가 높아도 threshold 0.5의 RF는 FN 144건이어서 운영 손실까지 설명하지 못한다.

## Q3-02

**문항**: 규제(Ridge/Lasso)가 모델의 복잡도를 어떻게 제어하는지, Alpha 값 변화에 따른 계수 변화 그래프를 근거로 설명할 수 있는가? L1과 L2의 차이를 이 데이터셋 결과에서 어떻게 확인했는가?

**답변**: Ridge의 L2는 계수를 연속적으로 축소하고 Lasso의 L1은 일부 계수를 정확히 0으로 만든다. Lasso α=1에서 age/spending/card가 0, α=100에서는 전부 0이지만 Ridge α=100은 주요 계수가 남는다. StandardScaler 이후의 계수이므로 원래 단위의 직접 효과와 구분한다.

## Q3-03

**문항**: 앙상블 기법(Random Forest/Boosting)이 단일 모델의 편향이나 분산을 줄이는 원리는 무엇이며, 실제 성능 결과에서 이 효과를 어떻게 확인했는가?

**답변**: RF 임계값을 test에서 고르지 않고 train 8,000행의 5-fold OOF F1으로 .25를 선택했다. 같은 test 2,000행에서 F1 .5161→.6785, recall .4000→.7958로 개선됐다. precision .7273→.5913, accuracy .9100→.9095의 비용도 기록하며 AUC .94176은 동일하다. AUC 는 임계값과 무관하게 동일하다.

## Q3-04

**문항**: 불균형 데이터를 처리할 때 SMOTE나 class\_weight를 선택한 이유는 무엇이며, 해당 방법을 Test Set에는 적용하지 않아야 하는 이유를 설명할 수 있는가?

**답변**: 소수 클래스의 합성 표본을 추가하지 않고 손실 가중치를 바꾸는 class_weight를 선택했다. balanced의 FN 감소와 FP 증가를 정량 비교하고 test는 실제 비율 그대로 평가한다. SMOTE를 쓰더라도 train/fold 내부만 재표본화해야 하며 test에 적용하면 분포와 평가가 왜곡된다.

## Q4-01

**문항**: 실제 서비스라면 모델의 성능(정확도)과 예측 속도 중 무엇을 더 우선시하시겠습니까?

**답변**: 이 산출물 기준에서는 연체 누락·오거절 비용과 검증 성능을 우선 확인하고 허용 p95 지연 안에서 가장 단순한 모델을 고르겠다. LR이 RF보다 AUC가 높은 점은 복잡도가 정답이 아님을 보여준다. 현재 제출물에는 실서비스 지연 벤치마크가 없으므로 속도 수치를 제시하지 않는다.

## Q4-02

**문항**: 이 모델이 실제 은행에 배포된다면, 오탐(정상인데 연체로 예측)과 미탐(연체인데 정상으로 예측) 중 어떤 것이 더 심각한 문제인가요? 금융 의사결정 관점에서 임계값(threshold)을 어떻게 조정하겠습니까?

**답변**: FN은 연체 손실 L, FP는 정상 고객 거절 비용 C이므로 어느 쪽이 심각한지는 L/C에 달렸다. None→balanced는 FN 72건 감소·FP 156건 증가라 손익분기 L/C=2.1667이다. 임계값은 검증 세트의 기대 비용으로 정하고 test 결과로 선택하지 않는다. 이는 합성 실험의 정책 해석이며 실제 은행 비용이 주어진 것은 아니다.

## 검증 결과

16문항 전부 검증 범위 내에서 실패 없이 확인했다(게이트 4/4 · `pytest` 18 passed · `check_mission.py` PASS).
