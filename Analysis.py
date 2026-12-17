from Results import save_csv
import csv
from pathlib import Path
import pandas as pd

#################### LOAD DATA ##################################

def loadOpenCV(trial):
    # Convert the latency, resources, predictions, and run_info dictionaries to lists of dictionaries for saving to CSV files.

    latency_opencv_path = Path(f"output/FinalTest/trial{trial}/raw/openCV_latency.csv")
    iou_opencv_path = Path(f"output/FinalTest/trial{trial}/raw/openCV_iou_results.csv")
    resources_opencv_path = Path(f"output/FinalTest/trial{trial}/raw/openCV_resources.csv")
    prediction_opencv_path = Path(f"output/FinalTest/trial{trial}/raw/openCV_predictions.csv")
    run_info_opencv_path = Path(f"output/FinalTest/trial{trial}/raw/openCV_run_info.csv")

    latency_opencv = pd.read_csv(latency_opencv_path).sort_values(by="image_id").reset_index(drop=True)
    iou_opencv = pd.read_csv(iou_opencv_path).sort_values(by="image_id").reset_index(drop=True)
    resources_opencv = pd.read_csv(resources_opencv_path)
    predictions_opencv = pd.read_csv(prediction_opencv_path).sort_values(by="image_id").reset_index(drop=True)
    run_info_opencv = pd.read_csv(run_info_opencv_path)

    return latency_opencv, resources_opencv, iou_opencv, predictions_opencv, run_info_opencv

def loadYolo(trial):
    latency_yolo_path = Path(f"output/FinalTest/trial{trial}/raw/yolo_latency.csv")
    iou_yolo_path = Path(f"output/FinalTest/trial{trial}/raw/yolo_iou_results.csv")
    resources_yolo_path = Path(f"output/FinalTest/trial{trial}/raw/yolo_resources.csv")
    prediction_yolo_path = Path(f"output/FinalTest/trial{trial}/raw/yolo_predictions.csv")
    run_info_yolo_path = Path(f"output/FinalTest/trial{trial}/raw/yolo_run_info.csv")

    latency_yolo = pd.read_csv(latency_yolo_path).sort_values(by="image_id").reset_index(drop=True)
    iou_yolo = pd.read_csv(iou_yolo_path).sort_values(by="image_id").reset_index(drop=True)
    resources_yolo = pd.read_csv(resources_yolo_path)
    prediction_yolo = pd.read_csv(prediction_yolo_path).sort_values(by="image_id").reset_index(drop=True)
    run_info_yolo = pd.read_csv(run_info_yolo_path)

    return latency_yolo, resources_yolo, iou_yolo, prediction_yolo, run_info_yolo

def loadGroundTruth():
    ground_truth_path = Path("output/FinalTest/ground_truth/ground_truth.csv")

    ground_truth = pd.read_csv(ground_truth_path).sort_values(by="image_id").reset_index(drop=True)

    return ground_truth

def strip_img_id(img_num, df_with_imgID):
    image_data = {}

    image_id = df_with_imgID["image_id"].iloc[img_num]
    lighting_condition = image_id.split("_")[1]
    position = int(image_id.split("_")[2])
    image_data = {
        "image_id": image_id,
        "lighting_condition": lighting_condition,
        "position": position
    }

    return image_data

def loadBackgroundMapping():

    path = Path("output/FinalTest/image_label_corrections.csv")

    mapping = pd.read_csv(path)

    if mapping["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in background mapping")

    if len(mapping) != 120:
        raise ValueError("Expected 120 background image mappings")

    return mapping

def loadPositionMapping():

    path = Path("output/FinalTest/position_mapping.csv")

    return pd.read_csv(path)

#################### CALCULATIONS ##################################

def avgLux():
    lux_path = Path("output/FinalTest/lux_measurements/lux_measurements.csv")

    # Read as strings to preserve recorded trailing zeros.
    lux_values = pd.read_csv(lux_path, dtype=str)

    lux_measurements = []

    for level_index, level in enumerate(["low", "med", "high"]):
        l = level_index * 10

        for i in range(11):
            before = lux_values.iloc[i, l:l+5].tolist()
            after = lux_values.iloc[i, l+5:l+10].tolist()

            before_numeric = [float(value) for value in before]
            after_numeric = [float(value) for value in after]

            avg_before = sum(before_numeric) / 5
            avg_after = sum(after_numeric) / 5

            measurement = {
                "position": i + 1,
                "lighting_condition": level,
                "avg_lux_before": avg_before,
                "avg_lux_after": avg_after,
            }

            # Preserve all five before measurements.
            for j in range(5):
                measurement[f"before_reading{j+1}"] = before[j]

            # Preserve all five after measurements.
            for j in range(5):
                measurement[f"after_reading{j+1}"] = after[j]

            lux_measurements.append(measurement)

    return pd.DataFrame(lux_measurements)

def calculate_average_latency_full(latency_opencv, latency_yolo):
    avg_full_opencv = float(latency_opencv["stored_image_end_to_end_ms"].mean())
    std_full_opencv = float(latency_opencv["stored_image_end_to_end_ms"].std())
    median_full_opencv = float(latency_opencv["stored_image_end_to_end_ms"].median())
    p95_full_opencv = float(latency_opencv["stored_image_end_to_end_ms"].quantile(0.95))

    avg_full_yolo = float(latency_yolo["stored_image_end_to_end_ms"].mean())
    std_full_yolo = float(latency_yolo["stored_image_end_to_end_ms"].std())
    median_full_yolo = float(latency_yolo["stored_image_end_to_end_ms"].median())
    p95_full_yolo = float(latency_yolo["stored_image_end_to_end_ms"].quantile(0.95))

    return {
        "avg_full_latency_openCV": avg_full_opencv,
        "std_full_latency_openCV": std_full_opencv,
        "median_full_latency_openCV": median_full_opencv,
        "p95_full_latency_openCV": p95_full_opencv,
        "avg_full_latency_yolo": avg_full_yolo,
        "std_full_latency_yolo": std_full_yolo,
        "median_full_latency_yolo": median_full_yolo,
        "p95_full_latency_yolo": p95_full_yolo
    }

def calculate_average_latency_processing(latency_opencv, latency_yolo):
    avg_processing_opencv = float(latency_opencv["processing_ms"].mean())
    std_processing_opencv = float(latency_opencv["processing_ms"].std())
    median_processing_opencv = float(latency_opencv["processing_ms"].median())
    p95_processing_opencv = float(latency_opencv["processing_ms"].quantile(0.95))

    avg_processing_yolo = float(latency_yolo["processing_ms"].mean())
    std_processing_yolo = float(latency_yolo["processing_ms"].std())
    median_processing_yolo = float(latency_yolo["processing_ms"].median())
    p95_processing_yolo = float(latency_yolo["processing_ms"].quantile(0.95))

    return {
        "avg_processing_latency_openCV": avg_processing_opencv,
        "std_processing_latency_openCV": std_processing_opencv,
        "median_processing_latency_openCV": median_processing_opencv,
        "p95_processing_latency_openCV": p95_processing_opencv,
        "avg_processing_latency_yolo": avg_processing_yolo,
        "std_processing_latency_yolo": std_processing_yolo,
        "median_processing_latency_yolo": median_processing_yolo,
        "p95_processing_latency_yolo": p95_processing_yolo
    }

def latency_analysis(latency_opencv, latency_yolo):
    avg_full_latency = calculate_average_latency_full(latency_opencv, latency_yolo)
    avg_processing_latency = calculate_average_latency_processing(latency_opencv, latency_yolo)

    return {
        "avg_full_latency": avg_full_latency,
        "avg_processing_latency": avg_processing_latency
    }

def calculate_fps(run_info_opencv, run_info_yolo, latency_opencv, latency_yolo):
    # Stored-image throughput from the timed benchmark (not live camera FPS).
    fps_results = {}

    for method, run_info, latency in [
        ("openCV", run_info_opencv, latency_opencv),
        ("yolo", run_info_yolo, latency_yolo)
    ]:
        if len(run_info) != 1:
            raise ValueError(f"Expected one run_info row for {method}")

        image_count = int(run_info["image_count"].iloc[0])
        run_elapsed_ms = float(run_info["run_elapsed_ms"].iloc[0])

        if image_count != len(latency) or run_elapsed_ms <= 0:
            raise ValueError(f"Invalid run_info measurements for {method}")

        if run_info["run_id"].iloc[0] != latency["run_id"].iloc[0]:
            raise ValueError(f"run_info and latency run IDs differ for {method}")

        fps_results[f"fps_{method}"] = image_count * 1000 / run_elapsed_ms

    return fps_results

def calculate_average_cpu(resources_opencv, resources_yolo):
    avg_cpu_opencv = float(resources_opencv["cpu_percent"].mean())
    std_cpu_opencv = float(resources_opencv["cpu_percent"].std())
    peak_cpu_opencv = float(resources_opencv["cpu_percent"].max())
    avg_cpu_yolo = float(resources_yolo["cpu_percent"].mean())
    std_cpu_yolo = float(resources_yolo["cpu_percent"].std())
    peak_cpu_yolo = float(resources_yolo["cpu_percent"].max())

    return {
        "avg_cpu_openCV": avg_cpu_opencv,
        "std_cpu_openCV": std_cpu_opencv,
        "peak_cpu_openCV": peak_cpu_opencv,
        "avg_cpu_yolo": avg_cpu_yolo,
        "std_cpu_yolo": std_cpu_yolo,
        "peak_cpu_yolo": peak_cpu_yolo
    }


def calculate_average_memory(resources_opencv, resources_yolo):
    avg_memory_opencv = float(resources_opencv["memory_rss_bytes"].mean() / 1_000_000)  # Convert bytes to megabytes
    std_memory_opencv = float(resources_opencv["memory_rss_bytes"].std() / 1_000_000)  # Convert bytes to megabytes
    peak_memory_opencv = float(resources_opencv["memory_rss_bytes"].max() / 1_000_000)
    avg_memory_yolo = float(resources_yolo["memory_rss_bytes"].mean() / 1_000_000)  # Convert bytes to megabytes
    std_memory_yolo = float(resources_yolo["memory_rss_bytes"].std() / 1_000_000)  # Convert bytes to megabytes
    peak_memory_yolo = float(resources_yolo["memory_rss_bytes"].max() / 1_000_000)

    return {
        "avg_memory_openCV": avg_memory_opencv,
        "std_memory_openCV": std_memory_opencv,
        "peak_memory_openCV": peak_memory_opencv,
        "avg_memory_yolo": avg_memory_yolo,
        "std_memory_yolo": std_memory_yolo,
        "peak_memory_yolo": peak_memory_yolo
    }

def calculate_average_temperature(resources_opencv, resources_yolo):
    avg_temp_opencv = float(resources_opencv["temperature_c"].mean())
    std_temp_opencv = float(resources_opencv["temperature_c"].std())
    peak_temp_opencv = float(resources_opencv["temperature_c"].max())
    avg_temp_yolo = float(resources_yolo["temperature_c"].mean())
    std_temp_yolo = float(resources_yolo["temperature_c"].std())
    peak_temp_yolo = float(resources_yolo["temperature_c"].max())

    return {
        "avg_temp_openCV": avg_temp_opencv,
        "std_temp_openCV": std_temp_opencv,
        "peak_temp_openCV": peak_temp_opencv,
        "avg_temp_yolo": avg_temp_yolo,
        "std_temp_yolo": std_temp_yolo,
        "peak_temp_yolo": peak_temp_yolo
    }

def resource_analysis(resources_opencv, resources_yolo):
    avg_cpu = calculate_average_cpu(resources_opencv, resources_yolo)
    avg_memory = calculate_average_memory(resources_opencv, resources_yolo)
    avg_temp = calculate_average_temperature(resources_opencv, resources_yolo)

    return {
        "avg_cpu": avg_cpu,
        "avg_memory": avg_memory,
        "avg_temp": avg_temp
    }

def calculate_average_IOU(IOU_opencv, IOU_yolo):

    if len(IOU_opencv) != 420 or len(IOU_yolo) != 420:
        raise ValueError("Expected 420 IoU records per method")

    if not IOU_opencv["image_id"].equals(IOU_yolo["image_id"]):
        raise ValueError("OpenCV and YOLO image IDs do not match")

    if (
        IOU_opencv["iou"].iloc[:300].isna().any()
        or IOU_yolo["iou"].iloc[:300].isna().any()
    ):
        raise ValueError("Missing IoU values in object-present images")

    avg_IOU_dictionary = {}

    for start in range(0, 300, 10):
        end = start + 10

        avg_IOU_opencv = float(IOU_opencv["iou"].iloc[start:end].mean())
        avg_IOU_yolo = float(IOU_yolo["iou"].iloc[start:end].mean())
        std_IOU_opencv = float(IOU_opencv["iou"].iloc[start:end].std())
        std_IOU_yolo = float(IOU_yolo["iou"].iloc[start:end].std())
        median_IOU_opencv = float(IOU_opencv["iou"].iloc[start:end].median())
        median_IOU_yolo = float(IOU_yolo["iou"].iloc[start:end].median())

        img_data = strip_img_id(start, IOU_opencv)
        lighting_condition = img_data["lighting_condition"]
        position = img_data["position"]

        avg_IOU_dictionary[f"Position_{position}_{lighting_condition}_avg_IOU"] = {
            "openCV": avg_IOU_opencv,
            "std_openCV": std_IOU_opencv,
            "median_openCV": median_IOU_opencv,
            "yolo": avg_IOU_yolo,
            "std_yolo": std_IOU_yolo,
            "median_yolo": median_IOU_yolo
        }

    total_avg_IOU_opencv = float(IOU_opencv["iou"].iloc[0:300].mean())
    total_std_IOU_opencv = float(IOU_opencv["iou"].iloc[0:300].std())
    total_median_IOU_opencv = float(IOU_opencv["iou"].iloc[0:300].median())
    total_avg_IOU_yolo = float(IOU_yolo["iou"].iloc[0:300].mean())
    total_std_IOU_yolo = float(IOU_yolo["iou"].iloc[0:300].std())
    total_median_IOU_yolo = float(IOU_yolo["iou"].iloc[0:300].median())

    total_avg_IOU = {
        "total_avg_IOU_openCV": total_avg_IOU_opencv,
        "total_std_IOU_openCV": total_std_IOU_opencv,
        "total_median_IOU_openCV": total_median_IOU_opencv,
        "total_avg_IOU_yolo": total_avg_IOU_yolo,
        "total_std_IOU_yolo": total_std_IOU_yolo,
        "total_median_IOU_yolo": total_median_IOU_yolo
    }

    return avg_IOU_dictionary, total_avg_IOU

def calculate_prediction_iou_50(predictions_opencv, predictions_yolo, ground_truth):
    # Percentage of individual predicted boxes with IoU >= 0.50.
    # This is separate from TP/FP matching, which allows one TP per object.
    results = {}

    for method, predictions in [
        ("openCV", predictions_opencv),
        ("yolo", predictions_yolo)
    ]:
        boxes = predictions.merge(
            ground_truth[["image_id", "gt_x1", "gt_y1", "gt_x2", "gt_y2"]],
            on="image_id",
            how="left",
            validate="many_to_one"
        )

        left = boxes[["pred_x1", "gt_x1"]].max(axis=1)
        top = boxes[["pred_y1", "gt_y1"]].max(axis=1)
        right = boxes[["pred_x2", "gt_x2"]].min(axis=1)
        bottom = boxes[["pred_y2", "gt_y2"]].min(axis=1)

        intersection = (right - left).clip(lower=0) * (bottom - top).clip(lower=0)
        prediction_area = (
            (boxes["pred_x2"] - boxes["pred_x1"]) *
            (boxes["pred_y2"] - boxes["pred_y1"])
        )
        ground_truth_area = (
            (boxes["gt_x2"] - boxes["gt_x1"]) *
            (boxes["gt_y2"] - boxes["gt_y1"])
        )

        union = prediction_area + ground_truth_area - intersection
        iou = (intersection / union).fillna(0)

        # No ground-truth box means a background image, so IoU is zero.
        boxes["iou_50_match"] = (iou >= 0.50) & boxes["gt_x1"].notna()
        results[method] = boxes.groupby("image_id")["iou_50_match"].sum()

    return results

def calculate_detection_results(image_comparison, threshold=0.50):

    results = image_comparison[
        ["trial", "image_id", "lighting_condition", "position",
         "object_present", "iou_openCV", "iou_yolo",
         "prediction_count_openCV", "prediction_count_yolo",
         "prediction_iou_50_count_openCV", "prediction_iou_50_count_yolo"]
    ].copy()

    for method in ["openCV", "yolo"]:

        present = results["object_present"]
        count = results[f"prediction_count_{method}"]
        iou = results[f"iou_{method}"]

        # Did the method produce any predictions?
        results[f"detected_{method}"] = count > 0

        # Does the best prediction correctly match the object?
        matched = present & (iou >= threshold)

        # Detection classification.
        results[f"tp_{method}"] = matched.astype(int)

        results[f"fp_{method}"] = (
            count - results[f"tp_{method}"]
        ).astype(int)

        results[f"fn_{method}"] = (
            present & ~matched
        ).astype(int)

        results[f"tn_{method}"] = (
            ~present & (count == 0)
        ).astype(int)

        results[f"successful_detection_{method}"] = (
            matched | (~present & (count == 0))
        )

    return results

############################## OUTPUT #########################################

def create_position_summary(trial, lux_data, position_iou_results, image_comparison):

    results = []

    for _, row in lux_data.iterrows():

        position = int(row["position"])
        lighting = row["lighting_condition"]

        key = f"Position_{position}_{lighting}_avg_IOU"

        iou = position_iou_results.get(key)

        if position <= 10 and iou is None:
            raise ValueError(f"Missing IoU results for {key}")

        group = image_comparison[
            (image_comparison["position"] == position) &
            (image_comparison["lighting_condition"] == lighting)
        ]

        metrics = {}
        for method in ["openCV", "yolo"]:

            metrics[f"avg_processing_ms_{method}"] = group[f"processing_ms_{method}"].mean()
            metrics[f"std_processing_ms_{method}"] = group[f"processing_ms_{method}"].std()
            metrics[f"median_processing_ms_{method}"] = group[f"processing_ms_{method}"].median()
            metrics[f"p95_processing_ms_{method}"] = group[f"processing_ms_{method}"].quantile(0.95)
            metrics[f"avg_end_to_end_ms_{method}"] = group[f"end_to_end_ms_{method}"].mean()
            metrics[f"std_end_to_end_ms_{method}"] = group[f"end_to_end_ms_{method}"].std()
            metrics[f"median_end_to_end_ms_{method}"] = group[f"end_to_end_ms_{method}"].median()
            metrics[f"p95_end_to_end_ms_{method}"] = group[f"end_to_end_ms_{method}"].quantile(0.95)

            tp = int(group[f"tp_{method}"].sum())
            fp = int(group[f"fp_{method}"].sum())
            fn = int(group[f"fn_{method}"].sum())
            tn = int(group[f"tn_{method}"].sum())

            metrics[f"tp_{method}"] = tp
            metrics[f"fp_{method}"] = fp
            metrics[f"fn_{method}"] = fn
            metrics[f"tn_{method}"] = tn
            metrics[f"precision_{method}"] = tp / (tp + fp) if tp + fp else None
            metrics[f"recall_{method}"] = tp / (tp + fn) if tp + fn else None
            metrics[f"false_negative_rate_{method}"] = fn / (tp + fn) if tp + fn else None
            metrics[f"f1_{method}"] = (
                2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
            )
            metrics[f"success_rate_{method}"] = group[f"successful_detection_{method}"].mean()
            metrics[f"avg_prediction_count_{method}"] = group[f"prediction_count_{method}"].mean()
            metrics[f"background_false_positive_rate_{method}"] = (
                group[f"detected_{method}"].mean() if position == 11 else None
            )
            prediction_count = int(group[f"prediction_count_{method}"].sum())
            matching_predictions = int(group[f"prediction_iou_50_count_{method}"].sum())
            metrics[f"iou_50_percent_{method}"] = (
                100 * matching_predictions / prediction_count if prediction_count else None
            )

        results.append({
            "trial": trial,
            **row.to_dict(),
            "avg_IOU_openCV": iou["openCV"] if iou else None,
            "std_IOU_openCV": iou["std_openCV"] if iou else None,
            "median_IOU_openCV": iou["median_openCV"] if iou else None,
            "avg_IOU_yolo": iou["yolo"] if iou else None,
            "std_IOU_yolo": iou["std_yolo"] if iou else None,
            "median_IOU_yolo": iou["median_yolo"] if iou else None,
            **metrics
        })

    summary = pd.DataFrame(results)

    if len(summary) != 33:
        raise ValueError(
            f"Expected 33 position/lighting groups, found {len(summary)}"
        )

    return summary

def create_trial_summary(trial, latency_results, resource_results, total_avg_IOU, fps_results):

    results = []

    for method in ["openCV", "yolo"]:

        results.append({
            "trial": trial,
            "method": method,

            "avg_processing_ms":
                latency_results["avg_processing_latency"][
                    f"avg_processing_latency_{method}"
                ],

            "std_processing_ms":
                latency_results["avg_processing_latency"][
                    f"std_processing_latency_{method}"
                ],

            "median_processing_ms":
                latency_results["avg_processing_latency"][
                    f"median_processing_latency_{method}"
                ],

            "p95_processing_ms":
                latency_results["avg_processing_latency"][
                    f"p95_processing_latency_{method}"
                ],

            "avg_end_to_end_ms":
                latency_results["avg_full_latency"][
                    f"avg_full_latency_{method}"
                ],

            "std_end_to_end_ms":
                latency_results["avg_full_latency"][
                    f"std_full_latency_{method}"
                ],

            "median_end_to_end_ms":
                latency_results["avg_full_latency"][
                    f"median_full_latency_{method}"
                ],

            "p95_end_to_end_ms":
                latency_results["avg_full_latency"][
                    f"p95_full_latency_{method}"
                ],

            "fps": fps_results[f"fps_{method}"],

            "avg_cpu_percent":
                resource_results["avg_cpu"][
                    f"avg_cpu_{method}"
                ],

            "std_cpu_percent":
                resource_results["avg_cpu"][
                    f"std_cpu_{method}"
                ],

            "peak_cpu_percent":
                resource_results["avg_cpu"][
                    f"peak_cpu_{method}"
                ],

            "avg_memory_mb":
                resource_results["avg_memory"][
                    f"avg_memory_{method}"
                ],

            "std_memory_mb":
                resource_results["avg_memory"][
                    f"std_memory_{method}"
                ],

            "peak_memory_mb":
                resource_results["avg_memory"][
                    f"peak_memory_{method}"
                ],

            "avg_temperature_c":
                resource_results["avg_temp"][
                    f"avg_temp_{method}"
                ],

            "std_temperature_c":
                resource_results["avg_temp"][
                    f"std_temp_{method}"
                ],

            "peak_temperature_c":
                resource_results["avg_temp"][
                    f"peak_temp_{method}"
                ],

            "avg_iou": total_avg_IOU[f"total_avg_IOU_{method}"],
            "std_iou": total_avg_IOU[f"total_std_IOU_{method}"],
            "median_iou": total_avg_IOU[f"total_median_IOU_{method}"]
        })

    return pd.DataFrame(results)

def correctLightingLabels(image_results, mapping):

    image_results = image_results.copy()

    # Extract original lighting labels.
    image_results["lighting_condition"] = (
        image_results["image_id"].str.split("_").str[1]
    )

    # Create image ID -> corrected lighting lookup.
    corrections = mapping.set_index("image_id")[
        "corrected_lighting_condition"
    ]

    # Apply corrections where they exist.
    corrected = image_results["image_id"].map(corrections)

    image_results["lighting_condition"] = corrected.fillna(
        image_results["lighting_condition"]
    )

    return image_results

def create_image_comparison(trial, latency_opencv, IOU_opencv, latency_yolo, IOU_yolo, position_iou_results):

    # Combine OpenCV results.
    opencv = latency_opencv.merge(
        IOU_opencv,
        on="image_id",
        validate="one_to_one"
    )

    opencv = opencv[
        ["image_id", "run_id", "execution_id",
         "processing_ms", "stored_image_end_to_end_ms",
         "iou", "prediction_count", "pred_x1", "pred_y1",
         "pred_x2", "pred_y2", "confidence"]
    ].rename(columns={
        "run_id": "run_id_openCV",
        "execution_id": "execution_id_openCV",
        "processing_ms": "processing_ms_openCV",
        "stored_image_end_to_end_ms": "end_to_end_ms_openCV",
        "iou": "iou_openCV",
        "prediction_count": "prediction_count_openCV",
        "pred_x1": "pred_x1_openCV",
        "pred_y1": "pred_y1_openCV",
        "pred_x2": "pred_x2_openCV",
        "pred_y2": "pred_y2_openCV",
        "confidence": "confidence_openCV"
    })

    # Combine YOLO results.
    yolo = latency_yolo.merge(
        IOU_yolo,
        on="image_id",
        validate="one_to_one"
    )

    yolo = yolo[
        ["image_id", "run_id", "execution_id",
         "processing_ms", "stored_image_end_to_end_ms",
         "iou", "prediction_count", "pred_x1", "pred_y1",
         "pred_x2", "pred_y2", "confidence"]
    ].rename(columns={
        "run_id": "run_id_yolo",
        "execution_id": "execution_id_yolo",
        "processing_ms": "processing_ms_yolo",
        "stored_image_end_to_end_ms": "end_to_end_ms_yolo",
        "iou": "iou_yolo",
        "prediction_count": "prediction_count_yolo",
        "pred_x1": "pred_x1_yolo",
        "pred_y1": "pred_y1_yolo",
        "pred_x2": "pred_x2_yolo",
        "pred_y2": "pred_y2_yolo",
        "confidence": "confidence_yolo"
    })

    # Check that both methods processed the same images.
    if set(opencv["image_id"]) != set(yolo["image_id"]):
        raise ValueError("OpenCV and YOLO image IDs do not match")

    # Combine both methods side by side.
    combined = opencv.merge(
        yolo,
        on="image_id",
        validate="one_to_one"
    )

    combined.insert(0, "trial", trial)

    if len(combined) != 420:
        raise ValueError(
            f"Expected 420 image records, found {len(combined)}"
        )

    position_keys = combined["image_id"].apply(
        lambda image_id: (
            f"Position_{image_id.split('_')[2]}_"
            f"{image_id.split('_')[1]}_avg_IOU"
        )
    )

    combined["avg_iou_openCV"] = position_keys.map(
        lambda key: position_iou_results.get(key, {}).get("openCV")
    )

    combined["std_iou_openCV"] = position_keys.map(
        lambda key: position_iou_results.get(key, {}).get("std_openCV")
    )

    combined["avg_iou_yolo"] = position_keys.map(
        lambda key: position_iou_results.get(key, {}).get("yolo")
    )

    combined["std_iou_yolo"] = position_keys.map(
        lambda key: position_iou_results.get(key, {}).get("std_yolo")
    )

    return combined

def add_experimental_data(comparison, lux_data, ground_truth, mapping):

    combined = comparison.copy()

    # Extract the original lighting and position from each image ID.
    image_parts = combined["image_id"].str.extract(
        r"^FinalTest\d+_(low|med|high)_(\d+)$"
    )

    if image_parts.isna().any().any():
        raise ValueError("One or more image IDs have an unexpected format")

    combined["lighting_condition"] = image_parts[0]
    combined["position"] = image_parts[1].astype(int)

    # Validate the background correction mapping.
    if mapping["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in correction mapping")

    background_ids = set(
        combined.loc[combined["position"] == 11, "image_id"]
    )

    if set(mapping["image_id"]) != background_ids:
        raise ValueError(
            "Background correction mapping does not match the background images"
        )

    corrections = mapping.set_index("image_id")[
        "corrected_lighting_condition"
    ]

    combined["lighting_condition"] = (
        combined["image_id"]
        .map(corrections)
        .fillna(combined["lighting_condition"])
    )

    # Add all lux readings and calculated averages.
    lux = lux_data.rename(columns={
        "avg_lux_before": "before_mean_lux",
        "avg_lux_after": "after_mean_lux",
        **{
            f"before_reading{i}": f"before_lux_{i}"
            for i in range(1, 6)
        },
        **{
            f"after_reading{i}": f"after_lux_{i}"
            for i in range(1, 6)
        }
    })

    combined = combined.merge(
        lux,
        on=["position", "lighting_condition"],
        how="left",
        validate="many_to_one"
    )

    if combined[["before_mean_lux", "after_mean_lux"]].isna().any().any():
        raise ValueError("Some images have no matching lux measurements")

    # Position 11 is background-only.
    combined["object_present"] = combined["position"] != 11

    # Add ground-truth bounding boxes.
    gt_columns = ["gt_x1", "gt_y1", "gt_x2", "gt_y2"]

    required = ["image_id"] + gt_columns
    missing = set(required) - set(ground_truth.columns)

    if missing:
        raise ValueError(f"Missing ground-truth columns: {missing}")

    if ground_truth["image_id"].duplicated().any():
        raise ValueError("Duplicate ground-truth image IDs")

    # If the original CSV records object presence, verify consistency.
    if "object_present" in ground_truth.columns:
        gt = ground_truth.rename(columns={
            "object_present": "ground_truth_object_present"
        })
    else:
        gt = ground_truth.copy()

    combined = combined.merge(
        gt,
        on="image_id",
        how="left",
        validate="one_to_one"
    )

    if "ground_truth_object_present" in combined.columns:
        recorded = combined["ground_truth_object_present"].dropna()
        recorded = recorded.astype(str).str.lower()

        if not recorded.isin(["true", "false", "1", "0"]).all():
            raise ValueError("Invalid object-present values in ground truth")

        expected = combined.loc[recorded.index, "object_present"]
        actual = recorded.isin(["true", "1"])

        if not (actual.to_numpy() == expected.to_numpy()).all():
            raise ValueError("Ground truth and image positions disagree")

        combined = combined.drop(
            columns="ground_truth_object_present"
        )

    # Every object-present image requires a complete ground-truth box.
    present = combined["object_present"]
    background = ~present

    if combined.loc[present, gt_columns].isna().any().any():
        raise ValueError("Missing ground-truth boxes for object images")

    if combined.loc[background, gt_columns].notna().any().any():
        raise ValueError("Background images unexpectedly contain ground-truth boxes")

    if len(combined) != 420:
        raise ValueError(f"Expected 420 images, found {len(combined)}")

    return combined


def create_detection_summary(trial, detection_results):

    results = []

    for method in ["openCV", "yolo"]:

        tp = int(detection_results[f"tp_{method}"].sum())
        fp = int(detection_results[f"fp_{method}"].sum())
        fn = int(detection_results[f"fn_{method}"].sum())
        tn = int(detection_results[f"tn_{method}"].sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        false_negative_rate = fn / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        success_rate = float(
            detection_results[f"successful_detection_{method}"].mean()
        )

        background = detection_results[
            ~detection_results["object_present"]
        ]

        # False-positive rate is the fraction of background images with any detection.
        false_positive_rate = float(
            (background[f"prediction_count_{method}"] > 0).mean()
        )

        prediction_count = int(detection_results[f"prediction_count_{method}"].sum())
        matching_predictions = int(detection_results[f"prediction_iou_50_count_{method}"].sum())
        iou_50_percent = (
            100 * matching_predictions / prediction_count if prediction_count else None
        )

        results.append({
            "trial": trial,
            "method": method,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "false_negative_rate": false_negative_rate,
            "f1": f1,
            "success_rate": success_rate,
            "background_false_positive_rate": false_positive_rate,
            "iou_50_percent": iou_50_percent
        })

    return pd.DataFrame(results)

def position_mapping(data, position_mapping):
    mapping = position_mapping.rename(columns={
        "position_num": "position",
        "position": "position_name",
        "orientation": "object_orientation"
    })

    data = data.merge(
        mapping[["position", "position_name", "object_orientation"]],
        on="position",
        how="left",
        validate="many_to_one"
    )

    position_index = data.columns.get_loc("position")

    for column in ["position_name", "object_orientation"]:
        data.insert(position_index + 1, column, data.pop(column))
        position_index += 1

    return data


if __name__ == "__main__":

    ground_truth = loadGroundTruth()
    background_mapping = loadBackgroundMapping()
    position_mapping_data = loadPositionMapping()

    lux_data = avgLux()

    trials = range(1, 11)

    for trial in trials:
        latency_opencv, resources_opencv, IOU_opencv, predictions_opencv, run_info_opencv = loadOpenCV(trial)
        latency_yolo, resources_yolo, IOU_yolo, predictions_yolo, run_info_yolo = loadYolo(trial)

        latency_results = latency_analysis(latency_opencv, latency_yolo)
        resource_results = resource_analysis(resources_opencv, resources_yolo)
        fps_results = calculate_fps(run_info_opencv, run_info_yolo, latency_opencv, latency_yolo)
        position_iou_results, total_avg_IOU = calculate_average_IOU(IOU_opencv, IOU_yolo)

        output_dir = Path("output/FinalTest/analysis")
        (output_dir / f"trial{trial}").mkdir(parents=True, exist_ok=True)

        trial_summary = create_trial_summary(trial, latency_results, resource_results, total_avg_IOU, fps_results)

        image_comparison = create_image_comparison(trial, latency_opencv, IOU_opencv, latency_yolo, IOU_yolo, position_iou_results)

        image_comparison = add_experimental_data(image_comparison, lux_data, ground_truth, background_mapping)

        # Check IoU for every saved prediction, not only the best box per image.
        prediction_iou_50 = calculate_prediction_iou_50(
            predictions_opencv, predictions_yolo, ground_truth
        )
        for method in ["openCV", "yolo"]:
            image_comparison[f"prediction_iou_50_count_{method}"] = (
                image_comparison["image_id"]
                .map(prediction_iou_50[method])
                .fillna(0).astype(int)
            )

        detection_results = calculate_detection_results(image_comparison)
        detection_results = position_mapping(detection_results, position_mapping_data)

        detection_summary = create_detection_summary(trial, detection_results)

        trial_summary = trial_summary.merge(
            detection_summary,
            on=["trial", "method"],
            how="left",
            validate="one_to_one"
        )

        trial_summary.to_csv(output_dir / f"trial{trial}" / "trial_summary.csv", index=False)

        detection_columns = ["trial", "image_id"]

        for method in ["openCV", "yolo"]:
            detection_columns.extend([
                f"detected_{method}",
                f"successful_detection_{method}",
                f"tp_{method}",
                f"fp_{method}",
                f"fn_{method}",
                f"tn_{method}",
            ])

        image_comparison = image_comparison.merge(
            detection_results[detection_columns],
            on=["trial", "image_id"],
            validate="one_to_one"
        )

        image_comparison = position_mapping(image_comparison, position_mapping_data)

        image_comparison.to_csv(output_dir / f"trial{trial}" / "final_data_dictionary.csv", index=False)

        position_summary = create_position_summary(trial, lux_data, position_iou_results, image_comparison)
        position_summary = position_mapping(position_summary, position_mapping_data)

        position_summary.to_csv(output_dir / f"trial{trial}" / "position_summary.csv", index=False)