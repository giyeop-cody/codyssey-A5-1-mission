<div align="center">

# A5-1 · 대출 심사 ML 파이프라인

**규칙 베이스라인에서 시작해 회귀 · 분류 · 앙상블로 확장하고, 모든 판단 근거를 실행 결과 파일로 남긴 제출물**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-18%20passed-3fb950)](#-검증)
[![Gates](https://img.shields.io/badge/gates-4%2F4%20pass-3fb950)](#-검증)
[![Docs](https://img.shields.io/badge/docs-7개-58a6ff)](docs/)
[![제출 상태](https://img.shields.io/badge/제출%20상태-요구%201~8%20충족-3fb950)](docs/01-과제-정의.md#2-요구-사항-대응표)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[**발표 자료**](https://giyeop-cody.github.io/codyssey-A5-1-mission/) · [**문서**](docs/) · [**결과**](docs/04-결과.md) · [**재현**](docs/07-재현-가이드.md)

</div>

---

## 과제 소개

**A5-1 · 대출을 해줘도 될지 AI가 대신 판단해주는 시스템 만들기**
AI/SW 심화 · 표데이터 ML·해석(XAI) · 80h

은행이 대출 신청자를 심사할 때 **"이 사람이 연체할 가능성이 얼마인가"** 를 예측하는 시스템을 만듭니다.
미션이 제공하는 생성기 `data_gen.py` 가 만드는 합성 신용 데이터로, **하나의 데이터에서 두 문제**를 동시에 풉니다.

| 문제 | 타깃 | 출력 |
|---|---|---|
| **회귀** | `credit_score` | 0~1000 범위의 신용 점수 |
| **분류** | `is_overdue` | 0~1 범위의 연체 확률 |

### 이 과제가 어려운 이유

| 난점 | 수치 | 의미 |
|---|---|---|
| **불균형** | 연체율 **12.01%** | 전부 "정상"으로 찍어도 정확도 0.88 |
| **하한의 함정** | 전원 승인 = 0.8799 | 아무것도 안 하는 모델이 좋아 보임 |
| **비용 비대칭** | FN ≠ FP | 연체 누락과 정상 거절의 손실이 다름 |
| **임계값 의존** | 거절율 55.8% → 8.6% | 같은 모델이 임계에 따라 0.55 ~ 0.90 |

그래서 이 제출물은 모델 성능보다 **비교 기준을 세우는 것**에서 시작합니다.

### 미션 요구 8개와 대응

| # | 요구 | 대응 |
|---|---|---|
| 1 | 제공 생성기 사용 (수정 금지) | 수정 0 · sha256 기록 |
| 2 | if-else 규칙 5개 이상 + 비교표 | 6규칙 점수제 + 공정 비교 |
| 3 | Pipeline/ColumnTransformer 전처리 | `ColumnTransformer` + assert 4종 |
| 4 | 불균형 처리 + 혼동행렬·ROC | `class_weight` + 그림 2장 |
| 4 | Ridge/Lasso α 스윕 + 계수 그래프 | α 5구간 + 3패널 그림 |
| 4 | RandomForest + GridSearchCV | 12조합 + 단일 트리 비교군 |
| 최종 | 예측값·확률 출력 | 신용점수 · 연체확률 |
| 최종 | 비교표(Acc·F1·AUC·Recall) | 4개 전부 |

> 요구 1~8 전체 대응표와 데이터 명세는 [과제 정의](docs/01-과제-정의.md) 에 있습니다.

<br>

## 왜 이 레포를 봐야 하는가

대부분의 ML 제출물은 **잘 나온 숫자**를 보여줍니다. 이 레포는 다르게 시작합니다.

> **"규칙 기반 모델이 아무것도 안 하는 모델보다 나쁘다."**

| 모델 | 정확도 |
|---|---|
| if-else 규칙 (임계 4) | **0.5516** |
| 아무도 거절하지 않음 | **0.8799** |

여기서 출발해 **왜 나쁜지**(임계값), **어떻게 고치는지**(스윕), **ML 은 진짜 나은지**(공정 비교)를 순서대로 풉니다.
결론은 숫자로만 씁니다.

<br>

## 파이프라인

```
data_gen.py (미션 원본, 수정 0)
      │
      ▼
[E0] 데이터 실측 ──────── 연체율 · 상관 · clip 도달률
      │
      ▼
[P2] 규칙 베이스라인 ──── 6규칙 · 임계 스윕 · 하한 3종
      │
      ▼
[P3] 전처리 ──────────── ColumnTransformer + Pipeline
      │                 fit 은 train 에만 (assert 4종)
      │
      ├─────────┬─────────┬─────────┐
      ▼         ▼         ▼         ▼
   [P4]      [P5]      [P6]      공정비교
   회귀      분류      앙상블     규칙 vs ML
      │         │         │         │
      └─────────┴─────────┴─────────┘
                    ▼
          [P7·P8] 재현 계층
   run_all · record_gates · check_mission · 대조
```

<details>
<summary><b>모듈 구성 보기</b></summary>

| 경로 | 역할 |
|---|---|
| `src/` | 9개 모듈 — 규칙·전처리·회귀·분류·앙상블·공정비교·리포트 |
| `scripts/` | 5개 스크립트 — 실행·게이트·점검·대조 |
| `tests/` | 3개 파일 · 18개 테스트 |
| `reports/` | 10개 JSON + analysis.md **(모든 숫자의 출처)** |
| `figures/` | 5장 PNG |
| `index.html` | 발표 자료 20장 |
| `docs/` | 상세 문서 7편 |

</details>

<br>

## 핵심 결과

<table>
<tr>
<td width="25%" align="center">

**F1 향상**
### 57%
<sub>규칙 0.4316 → RF 0.6785</sub>

</td>
<td width="25%" align="center">

**AUC**
### 0.9505
<sub>규칙 0.8108 대비 +17%</sub>

</td>
<td width="25%" align="center">

**회귀 R²**
### 0.8607
<sub>RMSE 29.37 ≈ 노이즈 하한</sub>

</td>
<td width="25%" align="center">

**손익분기**
### 2.17
<sub>FN/FP 비용 비율</sub>

</td>
</tr>
</table>

**그리고 정직한 반전 하나** — 앙상블이 최고가 아닙니다.

| 비교 | AUC | 정확도 | F1 | 판정 |
|---|---|---|---|---|
| RandomForest vs **Logistic Regression** | 0.9418 < 0.9505 | 0.9100 < 0.9205 | 0.5161 < 0.6345 | **RF 열세** |
| RandomForest vs **단일 트리** | 0.9418 > 0.9201 | 0.9100 < 0.9115 | 0.5161 < 0.6075 | **AUC 만 우위** |

<br>

## 시각 자료

<div align="center">

| ROC · 혼동행렬 | α 계수 경로 |
|---|---|
| <img src="figures/03_roc.png" width="380"> | <img src="figures/01_alpha_path.png" width="380"> |

| 특징 중요도 | 학습 곡선 |
|---|---|
| <img src="figures/04_importance.png" width="380"> | <img src="figures/05_learning_curve.png" width="380"> |

</div>

<br>

## 검증

| 검사 | 명령 | 결과 |
|---|---|---|
| 게이트 4종 | `python scripts/record_gates.py` | **4 / 4 PASS** |
| 미션 원문 항목 | `python scripts/check_mission.py` | **27 / 27 PASS** |
| 자체 항목 | 〃 | **12 / 12 PASS** |
| 문서 숫자 대조 | `python scripts/cross_check_readme.py` | **46 / 46 PASS** |
| 테스트 | `MISSION_STRICT=1 python -m pytest -q` | **18 passed** |

<details>
<summary><b>게이트가 강제하는 것</b></summary>

| 게이트 | 강제 내용 |
|---|---|
| **G1** 하한 | 규칙이 하한보다 낮다는 사실을 같은 표에 병기 |
| **G2** 누수 | `fit` 이 train 에만 일어남을 assert 4종으로 증명 |
| **G3** 비용 | acc 변화와 FN·FP·손익분기를 동시 표기 |
| **G4** 실패 | Lasso α=100 계수 소멸을 표·그림에서 제거하지 않음 |

</details>

<br>

## 퀵스타트

```bash
pip install -r requirements.txt
python scripts/run_all.py     # 전체 재생성 (~80초)
python -m pytest -q           # 18 passed
```

데이터는 자동 생성되므로 별도 준비가 필요 없습니다.

<details>
<summary><b>발표 자료 보기</b></summary>

```bash
python3 -m http.server 8000   # → http://localhost:8000
```

또는 [배포 주소](https://giyeop-cody.github.io/codyssey-A5-1-mission/) · `index.html` 직접 열기.
</details>

<br>

## 환경과 제약

| 항목 | 내용 |
|---|---|
| Python | **3.10 이상** (3.10.20 · 3.11.2 · 3.13.16 확인) |
| 의존성 | scikit-learn · pandas · numpy · matplotlib (+pytest) |
| 사용 안 함 | 딥러닝 프레임워크 · imblearn · xgboost |
| 데이터 | 미션 제공 `data_gen.py`, **수정 0** (sha256 기록) |

**알려진 제약 2건**

- **범주형 인코딩**: 명세는 요구하지만 제공 생성기가 수치 6열만 만듭니다. 분기는 구현·테스트했고, 생성기 수정 금지 조건 때문에 **명세 충돌로 기록**했습니다. → [상세](docs/06-한계와-제약.md)
- **SMOTE 미사용**: `class_weight='balanced'` 로 대체(미션 조항이 '또는'). imblearn 으로 별도 실측한 결과 효과가 사실상 동일했습니다.

<br>

## 문서

| # | 문서 | 내용 |
|---|---|---|
| 01 | [과제 정의](docs/01-과제-정의.md) | 요구사항·데이터 명세·평가 관점 |
| 02 | [파이프라인](docs/02-파이프라인.md) | 단계별 설계·모듈 책임·재현 계층 |
| 03 | [모델링](docs/03-모델링.md) | 규칙·회귀·분류·앙상블 설계 결정 |
| 04 | [결과](docs/04-결과.md) | 전체 비교표·α 스윕·확률 샘플 |
| 05 | [검증](docs/05-검증.md) | 게이트·테스트·재현성 |
| 06 | [한계와 제약](docs/06-한계와-제약.md) | 명세 충돌·환경 제약·해석 한계 |
| 07 | [재현 가이드](docs/07-재현-가이드.md) | 클린 클론부터 검증까지 |
| — | [발표 자료](index.html) | 20장 슬라이드 |

<br>

## 기여

이 레포는 미션 제출물이라 외부 기여는 받지 않습니다.
다만 **재현이 안 되는 지점**을 발견하시면 이슈로 알려주세요 — 그게 이 레포가 가장 중요하게 여기는 피드백입니다.

<br>

<div align="center">
<sub>숫자는 <a href="reports/analysis.md">reports/</a> 에서만 나옵니다 · 문서의 모든 수치는 스크립트가 대조합니다</sub>
</div>

<br>

<div align="center">
<sub>숫자는 <a href="reports/analysis.md">reports/</a> 에서만 나옵니다 · 문서의 모든 수치는 스크립트가 대조합니다</sub>
</div>
