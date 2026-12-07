"""Train the forward surrogate, report held-out accuracy, save the final model.

    python scripts/train.py [--warm-cache]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from inductor_designer.config import REPORT_DIR  # noqa: E402
from inductor_designer.data import geometry_key, load_dataset  # noqa: E402
from inductor_designer.forward_model import DEFAULT_MODEL_PATH, ForwardModel, error_table  # noqa: E402


def main() -> None:
    t0 = time.time()
    data = load_dataset()
    print(f"dataset: {len(data):,} valid rows, {geometry_key(data).nunique():,} geometries")

    # Split by geometry so that no geometry is seen at another frequency in training.
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                  .split(data, groups=geometry_key(data)))
    train, test = data.iloc[tr], data.iloc[te]
    model = ForwardModel().fit(train)
    table = error_table(test[["L", "Q"]], model.predict(test), test["freq_mhz"])
    print("\nheld-out accuracy (unseen geometries):")
    print(table.round(3).to_string(index=False))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(REPORT_DIR / "forward_model_accuracy.csv", index=False)

    final = ForwardModel().fit(data)
    final.metrics = table.round(4).to_dict(orient="list")
    path = final.save(DEFAULT_MODEL_PATH)
    if "--warm-cache" in sys.argv:
        from inductor_designer.designer import Designer
        designer = Designer(final, data)
        for f in designer.frequencies:
            print(f"  caching candidates @ {f:g} MHz: {len(designer.candidates(f)):,}")
    print(f"\nsaved {path} ({path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
