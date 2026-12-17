from pathlib import Path
import pandas as pd

from Analysis import calculate_prediction_iou_50
from Analysis import calculate_detection_results
from Analysis import create_detection_summary

# Separate script for robustness analysis of detection methods using water bottle


def load_data(dataset, trial):

    raw_path = Path(
        f"output/{dataset}/trial{trial}/raw"
    )

    ground_truth = pd.read_csv(
        Path(f"output/{dataset}/ground_truth/ground_truth.csv")
    )

    ground_truth["object_present"] = (
        ground_truth["object_present"]
        .astype(str).str.lower()
        .map({"true": True, "false": False})
    )

    if ground_truth["object_present"].isna().any():
        raise ValueError("Invalid object presence value.")

    comparison = ground_truth[
        ["image_id", "object_present"]
    ].copy()

    comparison["trial"] = trial

    comparison["lighting_condition"] = (
        comparison["image_id"].str.split("_").str[1]
    )

    comparison["position"] = (
        comparison["image_id"].str.split("_").str[-1].astype(int)
    )

    if len(comparison) != 60 or comparison["image_id"].duplicated().any():
        raise ValueError("Expected 60 unique images.")

    for method in ["openCV", "yolo"]:

        iou_data = pd.read_csv(
            raw_path / f"{method}_iou_results.csv"
        )

        iou_data = iou_data[
            ["image_id", "iou", "prediction_count"]
        ].rename(columns={
            "iou": f"iou_{method}",
            "prediction_count": f"prediction_count_{method}"
        })

        comparison = comparison.merge(
            iou_data,
            on="image_id",
            validate="one_to_one"
        )

    if len(comparison) != 60:
        raise ValueError("Missing IoU results.")

    predictions_opencv = pd.read_csv(
        raw_path / "openCV_predictions.csv"
    )

    predictions_yolo = pd.read_csv(
        raw_path / "yolo_predictions.csv"
    )

    prediction_iou_50 = calculate_prediction_iou_50(
        predictions_opencv,
        predictions_yolo,
        ground_truth
    )

    for method in ["openCV", "yolo"]:

        comparison[f"prediction_iou_50_count_{method}"] = (
            comparison["image_id"]
            .map(prediction_iou_50[method])
            .fillna(0).astype(int)
        )

    return comparison

def calculate_summary(trial, detection_results):

    results = []

    for lighting in ["all", "low", "med", "high"]:

        if lighting == "all":
            data = detection_results
        else:
            data = detection_results[
                detection_results["lighting_condition"] == lighting
            ]

        summary = create_detection_summary(trial, data)

        summary["lighting_condition"] = lighting
        summary["image_count"] = len(data)

        for method in ["openCV", "yolo"]:

            iou = data.loc[
                data["object_present"],
                f"iou_{method}"
            ]

            summary.loc[
                summary["method"] == method, "mean_iou"
            ] = iou.mean()

            summary.loc[
                summary["method"] == method, "median_iou"
            ] = iou.median()

            summary.loc[
                summary["method"] == method, "std_iou"
            ] = iou.std()

        results.append(summary)

    return pd.concat(results, ignore_index=True)

if __name__ == "__main__":

    dataset = "RobustnessTest"
    trial = 1

    output_dir = Path(
        f"output/{dataset}/analysis"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = load_data(dataset, trial)

    detection_results = calculate_detection_results(
        comparison
    )

    summary = calculate_summary(
        trial,
        detection_results
    )

    detection_results.to_csv(
        output_dir / "detection_results.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "detection_summary.csv",
        index=False
    )

