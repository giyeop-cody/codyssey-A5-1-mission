"""A5-1 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_규칙_vs_전원_승인_다수클래스_하한을_함께():
    """[G1] 규칙 vs **전원 승인(다수클래스)** 하한을 함께 표기 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_fit은_train에만_assert_4종_P():
    """[G2] fit은 train에만 (assert 4종) + Pipeline CV | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_class_weight_변경_시_acc_FN():
    """[G3] class_weight 변경 시 acc·FN·FP·손익분기 동시 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

@needs()
def test_04_G4_Lasso_스윕_0_01_100에서_100():
    """[G4] Lasso α 스윕 0.01~100에서 α=100 계수 0 표시 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G4")

