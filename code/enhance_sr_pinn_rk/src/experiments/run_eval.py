"""Enhanced SR-PINN-RK evaluation entry."""

from __future__ import annotations

import sys
from pathlib import Path

COMMON_SRC = Path(__file__).resolve().parents[3] / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from src.experiments.run_enhanced_sr_train import evaluate, load_yaml, parse_args


def main() -> None:
    evaluate(load_yaml(parse_args().config))


if __name__ == "__main__":
    main()
