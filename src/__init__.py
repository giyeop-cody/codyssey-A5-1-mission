"""A5-1 미션 구현 패키지.

루트(config.py)를 import 경로에 올려둔다 — 어느 진입점(scripts/·tests/)에서 불려도
상수의 단일 출처가 하나로 유지되게.
"""
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
