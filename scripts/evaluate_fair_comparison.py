"""공정 비교만 단독 재실행한다(전체 재현은 scripts/run_all.py 가 함께 수행).

전제: reports/ensemble.json(RF 최적 파라미터)이 이미 있어야 한다.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import _common, fair_comparison  # noqa: E402


def main() -> None:
    ens = json.loads((ROOT / "reports" / "ensemble.json").read_text(encoding="utf-8"))
    out = fair_comparison.run(_common.ensure_data(), ens["프로토콜B_train만_cv5_채택"]["best_params"])
    _common.write_json(ROOT / "reports" / "fair-comparison.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
