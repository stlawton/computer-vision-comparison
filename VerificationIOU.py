import torch
from torchvision import ops
import cv2 as cv
import pandas as pd
from pathlib import Path

# Script to calculate Intersection over Union (IoU) for double blind verification of ground-truth bounding boxes.
# Compares the ground-truth bounding boxes with verification annotations and computes IoU for each image.

def get_iou(dataset, verification_csv, ground_truth_csv):

    ground_truth_df = pd.read_csv(ground_truth_csv)
    verification_df = pd.read_csv(verification_csv)

    results = []

    image_dir = Path(f"Datasets/{dataset}")

    output_dir = Path(
        f"output/{dataset}/ground_truth/verification/iou_image"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    if len(verification_df) != 84:
        raise ValueError("Expected 84 verification annotations.")

    if verification_df["image_id"].duplicated().any():
        raise ValueError("Duplicate verification image IDs.")

    if ground_truth_df["image_id"].duplicated().any():
        raise ValueError("Duplicate original image IDs.")

    for _, verification in verification_df.iterrows():

        image_id = verification["image_id"]

        ground_truth = ground_truth_df[
            ground_truth_df["image_id"] == image_id
        ]

        if ground_truth.empty:
            raise ValueError(
                f"Original annotation not found: {image_id}"
            )

        gt = ground_truth.iloc[0]

        img = cv.imread(str(image_dir / f"{image_id}.jpg"))

        if img is None:
            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        output_image = img.copy()

        gt_present = str(
            gt["object_present"]
        ).lower() == "true"

        verification_present = str(
            verification["object_present"]
        ).lower() == "true"

        presence_agreement = (
            gt_present == verification_present
        )

        gt_box = None
        verification_box = None
        iou = None
        review_required = False

        # Draw original annotation in red.
        if gt_present:

            gt_box = torch.tensor([[
                gt["gt_x1"],
                gt["gt_y1"],
                gt["gt_x2"],
                gt["gt_y2"]
            ]], dtype=torch.float32)

            x1, y1, x2, y2 = gt_box[0].int().tolist()

            cv.rectangle(
                output_image,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

        # Draw verification annotation in green.
        if verification_present:

            verification_box = torch.tensor([[
                verification["gt_x1"],
                verification["gt_y1"],
                verification["gt_x2"],
                verification["gt_y2"]
            ]], dtype=torch.float32)

            x1, y1, x2, y2 = (
                verification_box[0].int().tolist()
            )

            cv.rectangle(
                output_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Calculate agreement IoU.
        if gt_present and verification_present:

            iou = ops.box_iou(
                gt_box, verification_box
            )[0, 0].item()

            if iou < 0.80:
                review_required = True

        # Review disagreements in object presence.
        elif not presence_agreement:

            review_required = True

        results.append({
            "image_id": image_id,
            "gt_object_present": gt_present,
            "verification_object_present": verification_present,
            "presence_agreement": presence_agreement,
            "gt_x1": gt["gt_x1"],
            "gt_y1": gt["gt_y1"],
            "gt_x2": gt["gt_x2"],
            "gt_y2": gt["gt_y2"],
            "verification_x1": verification["gt_x1"],
            "verification_y1": verification["gt_y1"],
            "verification_x2": verification["gt_x2"],
            "verification_y2": verification["gt_y2"],
            "iou": iou,
            "review_required": review_required
        })

        cv.imwrite(
            str(output_dir /
                f"verification_{image_id}_IOUResult.jpg"),
            output_image
        )

    return results

def calculate_verification_summary(iou_df):

    valid_iou = iou_df["iou"].dropna()

    summary = {
        "total_images": len(iou_df),
        "dataset_percentage": len(iou_df) / 420 * 100,
        "bounding_boxes_compared": len(valid_iou),
        "mean_iou": valid_iou.mean(),
        "median_iou": valid_iou.median(),
        "std_iou": valid_iou.std(),
        "min_iou": valid_iou.min(),
        "max_iou": valid_iou.max(),
        "iou_below_threshold": (valid_iou < 0.80).sum(),
        "iou_meeting_threshold": (valid_iou >= 0.80).sum(),
        "iou_meeting_threshold_percent":
            (valid_iou >= 0.80).mean() * 100,
        "presence_disagreements":
            (~iou_df["presence_agreement"]).sum(),
        "presence_agreement_percent":
            iou_df["presence_agreement"].mean() * 100,
        "images_requiring_review":
            iou_df["review_required"].sum()
    }

    return summary


if __name__ == "__main__":

    dataset = "FinalTest"

    verification_path = Path(
        f"output/{dataset}/ground_truth/verification"
    )

    verification_csv = (
        verification_path / "ground_truth_verification.csv"
    )

    ground_truth_csv = Path(
        f"output/{dataset}/ground_truth/ground_truth.csv"
    )

    iou_results = get_iou(
        dataset,
        verification_csv,
        ground_truth_csv
    )

    iou_df = pd.DataFrame(iou_results)

    iou_df.to_csv(
        verification_path / "verification_iou_results.csv",
        index=False
    )

    summary = calculate_verification_summary(iou_df)

    pd.DataFrame([summary]).to_csv(
        verification_path / "verification_summary.csv",
        index=False
    )

    review_df = iou_df[
        iou_df["review_required"] == True
    ]

    review_df.to_csv(
        verification_path / "annotations_requiring_review.csv",
        index=False
    )