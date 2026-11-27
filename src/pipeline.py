"""End-to-end, re-runnable pipeline: raw CSV -> validated -> model -> scored output."""
from __future__ import annotations

import sys

from . import risk_score, train
from .data_load import load_raw, validate


def main() -> int:
    print("== 1/3 Validate data =========================================")
    report = validate(load_raw())
    for k in ("rows", "duplicate_pks", "orphan_fks", "integrity_ok"):
        print(f"  {k}: {report[k]}")
    if not report["integrity_ok"]:
        print("Data integrity check failed - aborting.")
        return 1
    print("== 2/3 Train & evaluate models ===============================")
    train.main()
    print("== 3/3 Score applications & customers ========================")
    risk_score.main()
    print("Done. Outputs: models/, reports/, datasets/processed/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
