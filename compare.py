import pandas as pd
import numpy as np
from pathlib import Path

# Script to compare original and updated IoU results for each trial in the FinalTest dataset.
# Ensures that all image IDs and IoU values match between the two sets of results.
# Script was created to verify the consistency of IoU results after IOU.py modifications.

for trial in range(1, 10):
    directory = Path(f"output/FinalTest/trial{trial}/raw")

    # Read the original IoU results for the current trial.
    original = pd.read_csv(
        directory / "openCV_iou_results_old.csv"
    )

    # Read the updated IoU results for the current trial.
    updated = pd.read_csv(
        directory / "openCV_iou_results.csv"
    )

    # Merge the original and updated IoU results on the image ID to facilitate comparison.
    comparison = original.merge(
        updated[["image_id", "iou"]],
        on="image_id",
        suffixes=("_original", "_updated"),
        validate="one_to_one"
    )

    assert len(original) == len(updated) == len(comparison) == 420

    # Ensure that the number of entries in the original, updated, and comparison DataFrames is as expected.
    assert np.allclose(
        comparison["iou_original"],
        comparison["iou_updated"],
        rtol=0,
        atol=1e-6,
        equal_nan=True
    )

    print(f"Success: All 420 image IDs and IoU values match for trial {trial}.")