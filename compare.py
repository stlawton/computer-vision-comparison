import pandas as pd
import numpy as np
from pathlib import Path

for trial in range(1, 10):
    directory = Path(f"output/FinalTest/trial{trial}/raw")

    original = pd.read_csv(
        directory / "openCV_iou_results_old.csv"
    )

    updated = pd.read_csv(
        directory / "openCV_iou_results.csv"
    )

    comparison = original.merge(
        updated[["image_id", "iou"]],
        on="image_id",
        suffixes=("_original", "_updated"),
        validate="one_to_one"
    )

    assert len(original) == len(updated) == len(comparison) == 420

    assert np.allclose(
        comparison["iou_original"],
        comparison["iou_updated"],
        rtol=0,
        atol=1e-6,
        equal_nan=True
    )

    print(f"Success: All 420 image IDs and IoU values match for trial {trial}.")