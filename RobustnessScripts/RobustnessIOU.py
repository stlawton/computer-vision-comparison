from pathlib import Path
import pandas as pd
from IOU import get_iou

# Script to calculate Intersection over Union (IoU) for detection methods on the RobustnessTest dataset


if __name__ == "__main__":

    dataset = "RobustnessTest"
    trial = 1

    ground_truth_csv = Path(
        f"output/{dataset}/ground_truth/ground_truth.csv"
    )

    for method in ["openCV", "yolo"]:

        raw_path = Path(
            f"output/{dataset}/trial{trial}/raw"
        )

        prediction_csv = (
            raw_path / f"{method}_predictions.csv"
        )

        # Handle a method producing no detections.
        if not prediction_csv.exists():

            latency = pd.read_csv(
                raw_path / f"{method}_latency.csv"
            )

            if len(latency) != 60 or latency["detection_count"].sum() != 0:
                raise ValueError("Prediction file is missing.")

            pd.DataFrame(columns=[
                "image_id",
                "prediction_id",
                "pred_x1",
                "pred_y1",
                "pred_x2",
                "pred_y2",
                "confidence"
            ]).to_csv(prediction_csv, index=False)

        iou_results = get_iou(
            dataset,
            method,
            trial,
            prediction_csv,
            ground_truth_csv
        )

        iou_df = pd.DataFrame(iou_results)

        iou_df.to_csv(
            raw_path / f"{method}_iou_results.csv",
            index=False
        )