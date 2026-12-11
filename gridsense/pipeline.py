"""Run the whole GridSense pipeline end to end:  generate -> clean -> features -> train.

    python -m gridsense.pipeline          # full run
    python -m gridsense.pipeline --cv     # also run walk-forward cross-validation
"""
from __future__ import annotations

import argparse
import time

from . import features, generate, train


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="GridSense smart-meter pipeline")
    p.add_argument("--cv", action="store_true", help="run TimeSeriesSplit cross-validation too")
    args = p.parse_args(argv)

    t0 = time.time()
    print("[1/3] Generating synthetic smart-meter data")
    generate.main()
    print("[2/3] Cleaning + feature engineering")
    feats = features.main()
    print("[3/3] Training + evaluation")
    train.run(feats, do_cv=args.cv)
    print(f"\nPipeline finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
