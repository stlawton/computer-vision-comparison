from pathlib import Path
from itertools import product, combinations
import numpy as np
import pandas as pd
from scipy import stats

# Script runs statistical analysis on the FinalTest dataset comparing OpenCV and YOLO methods.
# Differences are always OpenCV minus YOLO, except in the execution-order table.
# Confidence intervals are unadjusted 95% percentile bootstrap intervals.
# The exact permutation p-values assume exchangeability of the paired methods
# within the selected trial/scene clusters. Scene positions are fixed design
# conditions, not randomly sampled independent scenes. Location sensitivity
# clusters both orientations at each of the five physical locations.
# Holm adjustment is applied across all tests in each inferential output file;
# see p_value and p_value_holm separately. The many subgroup analyses are
# exploratory, not a prespecified confirmatory test family.
# McNemar is included for comparison, not as cluster-aware primary evidence.

ANALYSIS_DIR = Path("output/FinalTest/analysis")
RAW_DIR = Path("output/FinalTest")
OUTPUT_DIR = ANALYSIS_DIR / "statistics"
TRIALS = range(1, 11)
METHODS = ["openCV", "yolo"]
BOOTSTRAP_SAMPLES = 5000
RANDOM_SEED = 42
IOU_THRESHOLD = 0.50

PERFORMANCE_METRICS = [
    "avg_processing_ms", "median_processing_ms", "p95_processing_ms",
    "avg_end_to_end_ms", "median_end_to_end_ms", "p95_end_to_end_ms",
    "fps", "avg_cpu_percent", "peak_cpu_percent",
    "avg_memory_mb", "peak_memory_mb",
    "avg_temperature_c", "peak_temperature_c"
]

ACCURACY_METRICS = [
    "mean_iou", "median_iou", "precision", "recall", "f1",
    "false_negative_rate", "success_rate", "iou_50_percent",
    "false_positive_boxes_per_image"
]

POSITION_FIELDS = [
    "iou_sum", "object_images", "tp", "fp", "fn", "tn",
    "successful_images", "prediction_count", "matching_predictions", "total_images"
]


#################### LOAD DATA ##################################

def load_trial_data(trial):
    path = ANALYSIS_DIR / f"trial{trial}" / "trial_summary.csv"

    data = pd.read_csv(path)

    if len(data) != 2 or set(data["method"]) != set(METHODS):
        raise ValueError(f"Expected one summary for each method in trial {trial}")

    if not (data["trial"] == trial).all():
        raise ValueError(f"Incorrect trial number in {path}")

    return data


def load_image_data(trial):
    path = ANALYSIS_DIR / f"trial{trial}" / "final_data_dictionary.csv"

    data = pd.read_csv(path).sort_values(by="image_id").reset_index(drop=True)

    if len(data) != 420 or data["image_id"].duplicated().any():
        raise ValueError(f"Expected 420 distinct image IDs in trial {trial}")

    if not (data["trial"] == trial).all():
        raise ValueError(f"Incorrect trial number in {path}")

    data["object_present"] = data["object_present"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )

    if data["object_present"].isna().any():
        raise ValueError("Unexpected object_present value")

    for lighting in ["low", "med", "high"]:
        group = data[data["lighting_condition"] == lighting]

        if len(group) != 140 or int(group["object_present"].sum()) != 100:
            raise ValueError(f"Unexpected image count for {lighting} in trial {trial}")

        counts = group.groupby("position").size()

        if set(counts.index) != set(range(1, 12)):
            raise ValueError(f"Missing position for {lighting} in trial {trial}")

        if not (counts.loc[1:10] == 10).all() or counts.loc[11] != 40:
            raise ValueError(f"Unexpected position counts for {lighting}")

    if not (data["object_present"] == (data["position"] != 11)).all():
        raise ValueError("Object presence and position disagree")

    return data


def load_ground_truth():
    path = RAW_DIR / "ground_truth" / "ground_truth.csv"

    ground_truth = pd.read_csv(path)

    if len(ground_truth) != 420 or ground_truth["image_id"].duplicated().any():
        raise ValueError("Expected 420 unique ground-truth image IDs")

    ground_truth["object_present"] = ground_truth["object_present"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )

    if ground_truth["object_present"].isna().any():
        raise ValueError("Unexpected ground-truth object_present value")

    return ground_truth.set_index("image_id")


#################### RECALCULATE DETECTION RESULTS ########################

# Recalculate detection results for each trial and method to independently verify against raw data. 

def calculate_iou(ground_truth_box, prediction_boxes):

    # Use float32 to match the bounding-box calculations in IOU.py.
    gt = np.asarray(ground_truth_box, dtype=np.float32)
    boxes = np.asarray(prediction_boxes, dtype=np.float32)

    intersection_upper = np.minimum(gt[2:], boxes[:, 2:])
    intersection_lower = np.maximum(gt[:2], boxes[:, :2])
    intersection_size = np.maximum(intersection_upper - intersection_lower, 0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]

    gt_area = (gt[2] - gt[0]) * (gt[3] - gt[1])
    prediction_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    return intersection / (gt_area + prediction_area - intersection)


def calculate_detection_results(data, ground_truth, trial):

    results = data[[
        "trial", "image_id", "lighting_condition", "position",
        "position_name", "object_orientation", "object_present",
        "before_mean_lux", "after_mean_lux"
    ] + [f"{when}_lux_{i}" for when in ["before", "after"] for i in range(1, 6)]].copy()

    if set(data["image_id"]) != set(ground_truth.index):
        raise ValueError("Ground truth and image data do not have the same image IDs")

    gt_columns = ["gt_x1", "gt_y1", "gt_x2", "gt_y2"]
    pred_columns = ["pred_x1", "pred_y1", "pred_x2", "pred_y2"]

    for method in METHODS:

        path = RAW_DIR / f"trial{trial}" / "raw" / f"{method}_predictions.csv"
        predictions = pd.read_csv(path)

        if not set(predictions["image_id"]).issubset(set(data["image_id"])):
            raise ValueError(f"Unexpected prediction image IDs in {path}")

        if predictions.duplicated(["image_id", "prediction_id"]).any():
            raise ValueError(f"Duplicate prediction IDs in {path}")

        prediction_groups = dict(tuple(predictions.groupby("image_id")))

        method_results = []

        for _, row in data.iterrows():

            image_id = row["image_id"]
            present = bool(row["object_present"])
            gt = ground_truth.loc[image_id]

            if present != bool(gt["object_present"]):
                raise ValueError(f"Ground-truth object presence disagrees for {image_id}")

            group = prediction_groups.get(image_id)
            count = len(group) if group is not None else 0
            best_iou = 0.0 if present else np.nan
            matching_predictions = 0

            if present:

                gt_box = gt[gt_columns].to_numpy(dtype=float)

                if not np.isfinite(gt_box).all() or (gt_box[2:] <= gt_box[:2]).any():
                    raise ValueError(f"Invalid ground-truth box for {image_id}")

                if count:
                    boxes = group[pred_columns].to_numpy(dtype=float)

                    if not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
                        raise ValueError(f"Invalid predicted box for {image_id}")

                    iou = calculate_iou(gt_box, boxes)
                    best_iou = float(iou.max())
                    matching_predictions = int((iou >= IOU_THRESHOLD).sum())

            elif gt[gt_columns].notna().any():
                raise ValueError(f"Unexpected ground-truth box for background {image_id}")

            # One object can produce at most one true positive.
            # All other predicted boxes count as false positives.
            tp = int(present and matching_predictions > 0)
            fp = count - tp
            fn = int(present and not tp)
            tn = int(not present and count == 0)

            method_results.append({
                f"iou_{method}": best_iou,
                f"prediction_count_{method}": count,
                f"prediction_iou_50_count_{method}": matching_predictions,
                f"tp_{method}": tp,
                f"fp_{method}": fp,
                f"fn_{method}": fn,
                f"tn_{method}": tn,
                f"successful_detection_{method}": int(tp or tn)
            })

        calculated = pd.DataFrame(method_results)

        # Verify the existing processed CSV against the raw bounding boxes.
        for column in calculated.columns:

            if column not in data.columns:
                continue

            old_values = data[column].to_numpy(dtype=float)
            new_values = calculated[column].to_numpy(dtype=float)

            if not np.allclose(old_values, new_values, rtol=1e-6, atol=1e-7, equal_nan=True):
                raise ValueError(f"Raw and processed results disagree: trial {trial}, {column}")

        results = pd.concat([results, calculated], axis=1)

    return results


def load_all_trials():

    summaries = []
    trial_checks = []
    image_data = None

    ground_truth = load_ground_truth()

    for trial in TRIALS:

        summary = load_trial_data(trial)
        data = load_image_data(trial)
        detection = calculate_detection_results(data, ground_truth, trial)

        # Determine which method actually ran first using recorded run IDs.
        start_times = {}

        for method in METHODS:

            run_ids = data[f"run_id_{method}"].unique()

            if len(run_ids) != 1:
                raise ValueError(f"Expected one run per method in trial {trial}")

            start_times[method] = pd.to_datetime(
                run_ids[0].split("_")[-1], format="%Y%m%dT%H%M%S%fZ", utc=True
            )

            for metric in ["tp", "fp", "fn", "tn"]:
                recorded = summary.loc[summary["method"] == method, metric].iloc[0]
                actual = detection[f"{metric}_{method}"].sum()

                if recorded != actual:
                    raise ValueError(f"Trial summary disagrees with raw {metric}: {trial}, {method}")

        if start_times["openCV"] == start_times["yolo"]:
            raise ValueError(f"Cannot determine execution order for trial {trial}")

        starting_method = min(start_times, key=start_times.get)
        summary["starting_method"] = starting_method
        summaries.append(summary)

        # Compare the full per-image detection results, not just trial totals.
        # If results vary, a single-trial accuracy analysis is not justified.
        check = detection.drop(columns="trial")

        if image_data is None:
            image_data = detection.copy()
        else:
            try:
                pd.testing.assert_frame_equal(
                    image_data.drop(columns="trial"), check,
                    check_exact=False, rtol=1e-6, atol=1e-7
                )
            except AssertionError as error:
                raise ValueError(
                    f"Detection results or image metadata change in trial {trial}. "
                    "Do not assume identical repeated detections."
                ) from error

        trial_checks.append({
            "trial": trial,
            "unique_image_ids": len(detection),
            "object_present": int(detection["object_present"].sum()),
            "object_absent": int((~detection["object_present"]).sum()),
            "raw_results_verified": True,
            "same_per_image_detection_as_trial1": True,
            "starting_method": starting_method
        })


    combined = pd.concat(summaries, ignore_index=True)

    if combined[PERFORMANCE_METRICS].isna().any().any():
        raise ValueError("Missing performance metrics")

    return combined, image_data, pd.DataFrame(trial_checks)


#################### STATISTICAL TESTS ##################################

# Functions for calculating confidence intervals, p-values, and Holm corrections for multiple comparisons.

# Calculate the 95% confidence interval for a set of values.
def calculate_interval(values):

    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]

    if len(finite) == 0:
        return np.nan, np.nan

    return tuple(np.percentile(finite, [2.5, 97.5]))

# Calculate the p-value for an observed statistic against a set of permutation results.
def calculate_p_value(observed, permutations):

    if not np.isfinite(observed) or not np.isfinite(permutations).all():
        return np.nan

    # Enumerating every allocation is exact; no Monte Carlo correction needed.
    return float(np.mean(np.abs(permutations) >= abs(observed) - 1e-12))

# Interpret the result of a statistical test based on the p-value and observed difference.
def interpret_result(p_value, difference):

    if not np.isfinite(p_value):
        return "No inferential conclusion"

    if p_value >= 0.05:
        return "No statistically significant difference at alpha=0.05"

    direction = "OpenCV higher" if difference > 0 else "YOLO higher"
    return f"{direction}; significant difference at alpha=0.05"

# Calculate Holm-adjusted p-values for multiple comparisons within each family.
def calculate_holm(data, family_column=None):

    data = data.copy()
    data["p_value_holm"] = np.nan

    groups = data.groupby(family_column, dropna=False) if family_column else [(None, data)]

    for _, group in groups:

        valid = group["p_value"].dropna().sort_values()
        n = len(valid)

        if not n:
            continue

        adjusted = np.maximum.accumulate(
            valid.to_numpy() * np.arange(n, 0, -1)
        ).clip(0, 1)

        data.loc[valid.index, "p_value_holm"] = adjusted

    # Provide the adjusted interpretation separately from the raw p-value.
    data["interpretation_holm"] = "No inferential conclusion"

    available = data["p_value_holm"].notna()
    data.loc[available, "interpretation_holm"] = (
        "Not significant after Holm correction"
    )
    data.loc[available & (data["p_value_holm"] < 0.05), "interpretation_holm"] = (
        "Significant after Holm correction"
    )

    return data

# Create performance statistics for each trial and method, including permutation tests and bootstrap confidence intervals.
def create_performance_statistics(trial_data, rng):

    results = []
    n = len(TRIALS)

    # The same index resamples both methods within each complete trial.
    indices = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    signs = np.array(list(product([-1, 1], repeat=n)))

    for metric in PERFORMANCE_METRICS:

        values = trial_data.pivot(index="trial", columns="method", values=metric)
        values = values.loc[list(TRIALS), METHODS]

        opencv = values["openCV"].to_numpy(dtype=float)
        yolo = values["yolo"].to_numpy(dtype=float)
        differences = opencv - yolo

        observed = float(differences.mean())
        p_value = calculate_p_value(observed, (signs * differences).mean(axis=1))

        opencv_ci = calculate_interval(opencv[indices].mean(axis=1))
        yolo_ci = calculate_interval(yolo[indices].mean(axis=1))
        difference_ci = calculate_interval(differences[indices].mean(axis=1))

        results.append({
            "metric": metric,
            "test": "exact paired trial permutation",
            "test_statistic": observed,
            "statistic_definition": "mean paired difference (OpenCV - YOLO)",
            "paired": True,
            "observation_unit": "complete trial",
            "n_trials": n,
            "permutation_count": len(signs),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "unique_images_per_trial": 420,
            "openCV_mean": opencv.mean(),
            "openCV_std": opencv.std(ddof=1),
            "openCV_ci_low": opencv_ci[0],
            "openCV_ci_high": opencv_ci[1],
            "yolo_mean": yolo.mean(),
            "yolo_std": yolo.std(ddof=1),
            "yolo_ci_low": yolo_ci[0],
            "yolo_ci_high": yolo_ci[1],
            "difference_openCV_minus_yolo": observed,
            "difference_ci_low": difference_ci[0],
            "difference_ci_high": difference_ci[1],
            "p_value": p_value,
            "ci_method": "95% paired trial percentile bootstrap",
            "why_test": "Both methods benchmarked in the same trial; image timings and resource samples within trials are repeated observations.",
            "interpretation": interpret_result(p_value, observed)
        })

    return calculate_holm(pd.DataFrame(results))


#################### ACCURACY CALCULATIONS ##################################

# Functions for calculating accuracy metrics based on object detection results.

# Calculate position totals for a given method within a group of images.
def calculate_position_totals(group, method):

    iou = group.loc[group["object_present"], f"iou_{method}"].to_numpy(dtype=float)

    if not np.isfinite(iou).all():
        raise ValueError("Missing object-present IoU")

    totals = [
        iou.sum(),
        int(group["object_present"].sum()),
        group[f"tp_{method}"].sum(),
        group[f"fp_{method}"].sum(),
        group[f"fn_{method}"].sum(),
        group[f"tn_{method}"].sum(),
        group[f"successful_detection_{method}"].sum(),
        group[f"prediction_count_{method}"].sum(),
        group[f"prediction_iou_50_count_{method}"].sum(),
        len(group)
    ]

    return np.array(totals, dtype=float), iou


# Build position data arrays for a given method, grouped by a specified cluster column.
def build_position_data(data, method, cluster_column):

    results = []
    iou_values = []

    for _, group in data.groupby(cluster_column, sort=True):

        totals, iou = calculate_position_totals(group, method)

        results.append(totals)
        iou_values.append(iou)

    if len({len(values) for values in iou_values}) != 1:
        raise ValueError("Different image counts between position clusters")

    return np.stack(results), np.stack(iou_values)


# Calculate accuracy metrics from position totals and median IoU values.
def calculate_accuracy_metrics(totals, median_iou):

    iou_sum, object_images, tp, fp, fn, tn, success, predictions, matches, images = totals.T

    def ratio(numerator, denominator, default=np.nan):
        return np.divide(
            numerator, denominator,
            out=np.full(len(totals), default, dtype=float),
            where=denominator != 0
        )

    return {
        "mean_iou": ratio(iou_sum, object_images),
        "median_iou": median_iou,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_negative_rate": ratio(fn, tp + fn),
        "success_rate": ratio(success, images),
        "iou_50_percent": 100 * ratio(matches, predictions),
        "false_positive_boxes_per_image": ratio(fp, images)
    }


def select_images(data, lighting, orientation):

    subset = data.copy()

    if lighting == "med_high":
        subset = subset[subset["lighting_condition"].isin(["med", "high"])]
    elif lighting != "all":
        subset = subset[subset["lighting_condition"] == lighting]

    if orientation != "all":
        subset = subset[subset["object_orientation"] == orientation]

    return subset

# Calculate accuracy statistics for a given subset of images, lighting condition, and object orientation.
def calculate_accuracy_statistics(data, lighting, orientation, cluster_column, rng):

    subset = select_images(data, lighting, orientation)

    present = subset[subset["object_present"]]
    background = subset[~subset["object_present"]]
    n_positions = present[cluster_column].nunique()

    if n_positions < 2:
        raise ValueError("At least two position clusters are needed")

    position_results = {}
    iou_results = {}
    background_results = {}

    for method in METHODS:

        position_results[method], iou_results[method] = build_position_data(
            present, method, cluster_column
        )
        background_results[method], _ = calculate_position_totals(background, method)

    # Keep the one background setup fixed. If background results differ by
    # method, pooled inference including it would not have a symmetric null.
    # In that situation, analyze object-present images separately instead.
    if not np.array_equal(background_results["openCV"], background_results["yolo"]):
        raise ValueError(
            "Background detection differs by method. A separate analysis of "
            "object-present images and background is required."
        )

    indices = rng.integers(0, n_positions, size=(BOOTSTRAP_SAMPLES, n_positions))
    swaps = np.array(list(product([False, True], repeat=n_positions)), dtype=bool)

    observed = {}
    bootstrap = {}
    permuted = {}

    # Initialize dictionaries to store observed, bootstrap, and permuted results for each method.
    for method, other in [("openCV", "yolo"), ("yolo", "openCV")]:

        positions = position_results[method]
        iou = iou_results[method]
        bg = background_results[method]

        base_totals = positions.sum(axis=0, keepdims=True) + bg
        base_median = np.array([float(np.median(iou))])
        observed[method] = calculate_accuracy_metrics(base_totals, base_median)

        sample_totals = positions[indices].sum(axis=1) + bg
        sample_median = np.median(iou[indices].reshape(BOOTSTRAP_SAMPLES, -1), axis=1)
        bootstrap[method] = calculate_accuracy_metrics(sample_totals, sample_median)

        # Swap the method labels for entire matched positions, retaining
        # all repeated images and lighting levels within that position.
        permuted_positions = np.where(
            swaps[:, :, None], position_results[other][None, :, :], positions[None, :, :]
        )
        permuted_iou = np.where(
            swaps[:, :, None], iou_results[other][None, :, :], iou[None, :, :]
        )

        totals = permuted_positions.sum(axis=1) + bg
        median = np.median(permuted_iou.reshape(len(swaps), -1), axis=1)
        permuted[method] = calculate_accuracy_metrics(totals, median)

    results = []

    # Compile results for each accuracy metric into a structured list of dictionaries.
    for metric in ACCURACY_METRICS:

        a = observed["openCV"][metric][0]
        b = observed["yolo"][metric][0]
        difference = a - b

        a_ci = calculate_interval(bootstrap["openCV"][metric])
        b_ci = calculate_interval(bootstrap["yolo"][metric])
        difference_ci = calculate_interval(bootstrap["openCV"][metric] - bootstrap["yolo"][metric])

        perm_diff = permuted["openCV"][metric] - permuted["yolo"][metric]
        p_value = calculate_p_value(difference, perm_diff)

        results.append({
            "lighting_condition": lighting,
            "object_orientation": orientation,
            "metric": metric,
            "test": "exact paired cluster permutation",
            "test_statistic": difference,
            "statistic_definition": "pooled metric difference (OpenCV - YOLO)",
            "paired": True,
            "observation_unit": cluster_column,
            "n_clusters": n_positions,
            "permutation_count": len(swaps),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "valid_difference_bootstrap_samples": int(np.isfinite(
                bootstrap["openCV"][metric] - bootstrap["yolo"][metric]
            ).sum()),
            "n_positions": present["position"].nunique(),
            "object_images": len(present),
            "background_images": len(background),
            "unique_images": len(subset),
            "openCV_value": a,
            "openCV_ci_low": a_ci[0],
            "openCV_ci_high": a_ci[1],
            "yolo_value": b,
            "yolo_ci_low": b_ci[0],
            "yolo_ci_high": b_ci[1],
            "difference_openCV_minus_yolo": difference,
            "difference_ci_low": difference_ci[0],
            "difference_ci_high": difference_ci[1],
            "p_value": p_value,
            "ci_method": "95% paired cluster percentile bootstrap; background fixed",
            "why_test": "Same images and matched scene groups; repeated frames within each cluster are not independent.",
            "interpretation": interpret_result(p_value, difference)
        })

    return results

# Create accuracy statistics for all lighting conditions and object orientations, including sensitivity analysis.
def create_accuracy_statistics(image_data, rng):

    results = []
    sensitivity = []

    for lighting in ["all", "low", "med", "high", "med_high"]:

        for orientation in ["all", "vertical", "horizontal"]:
            results.extend(calculate_accuracy_statistics(
                image_data, lighting, orientation, "position", rng
            ))

        # Positions 1-5 and 6-10 share physical locations. Use these five
        # locations as clusters in a conservative sensitivity analysis.
        sensitivity.extend(calculate_accuracy_statistics(
            image_data, lighting, "all", "position_name", rng
        ))

    primary = calculate_holm(pd.DataFrame(results))
    sensitivity = calculate_holm(pd.DataFrame(sensitivity))

    return primary, sensitivity

# Create McNemar statistics for each lighting condition and object orientation.
def create_mcnemar_statistics(image_data):

    results = []

    for lighting in ["all", "low", "med", "high", "med_high"]:

        for orientation in ["all", "vertical", "horizontal"]:

            group = select_images(image_data, lighting, orientation)

            for metric in ["success_rate", "recall"]:

                if metric == "recall":
                    subset = group[group["object_present"]]
                else:
                    subset = group

                opencv = subset["successful_detection_openCV"].astype(bool)
                yolo = subset["successful_detection_yolo"].astype(bool)

                both_success = int((opencv & yolo).sum())
                only_opencv = int((opencv & ~yolo).sum())
                only_yolo = int((~opencv & yolo).sum())
                both_fail = int((~opencv & ~yolo).sum())

                discordant = only_opencv + only_yolo

                if discordant:
                    p_value = stats.binomtest(
                        only_opencv, discordant, p=0.5, alternative="two-sided"
                    ).pvalue
                else:
                    p_value = 1.0

                results.append({
                    "lighting_condition": lighting,
                    "object_orientation": orientation,
                    "metric": metric,
                    "test": "exact McNemar (exploratory only)",
                    "test_statistic": min(only_opencv, only_yolo),
                    "paired": True,
                    "unique_image_pairs": len(subset),
                    "both_success": both_success,
                    "only_openCV_success": only_opencv,
                    "only_yolo_success": only_yolo,
                    "both_fail": both_fail,
                    "discordant_pairs": discordant,
                    "openCV_value": opencv.mean(),
                    "yolo_value": yolo.mean(),
                    "difference_openCV_minus_yolo": opencv.mean() - yolo.mean(),
                    "p_value": p_value,
                    "interpretation": "Exploratory: McNemar assumes independent image pairs; repeated images within each position may be correlated. Do not use as primary evidence. Use paired cluster CI and test instead."
                })

    return pd.DataFrame(results)


#################### DETECTION AND LUX SUMMARIES ##########################

# Create detection summaries for each lighting condition and object orientation, including background false positives.
def create_detection_summary(image_data):

    results = []

    for lighting in ["all", "low", "med", "high", "med_high"]:

        for orientation in ["all", "vertical", "horizontal"]:

            subset = select_images(image_data, lighting, orientation)
            background = subset[~subset["object_present"]]

            for method in METHODS:

                totals, iou = calculate_position_totals(subset, method)
                counts = dict(zip(POSITION_FIELDS, totals))
                metrics = calculate_accuracy_metrics(
                    totals.reshape(1, -1), np.array([np.median(iou)])
                )

                results.append({
                    "lighting_condition": lighting,
                    "object_orientation": orientation,
                    "method": method,
                    **counts,
                    **{metric: value[0] for metric, value in metrics.items()},
                    "std_iou": iou.std(ddof=1),
                    "background_images": len(background),
                    "background_false_positive_boxes": background[f"fp_{method}"].sum(),
                    "background_false_positive_rate": (
                        (background[f"prediction_count_{method}"] > 0).mean()
                        if len(background) else np.nan
                    )
                })

    return pd.DataFrame(results)

# Create lux statistics for each lighting condition and position, including stability checks and percent change calculations.
def create_lux_statistics(image_data):

    columns = ["lighting_condition", "position", "position_name",
               "before_mean_lux", "after_mean_lux"]
    reading_columns = [f"{when}_lux_{i}" for when in ["before", "after"] for i in range(1, 6)]

    positions = image_data[columns + reading_columns].drop_duplicates().copy()

    if len(positions) != 33 or positions.duplicated(["lighting_condition", "position"]).any():
        raise ValueError("Expected one lux record per position and lighting condition")

    readings = positions[reading_columns].apply(pd.to_numeric, errors="raise")

    positions["mean_lux"] = readings.mean(axis=1)
    positions["min_lux"] = readings.min(axis=1)
    positions["max_lux"] = readings.max(axis=1)
    positions["std_lux"] = readings.std(axis=1)

    if (positions["before_mean_lux"] <= 0).any():
        raise ValueError("Before lux must be positive to calculate stability")

    positions["absolute_percent_change"] = (
        (positions["after_mean_lux"] - positions["before_mean_lux"]).abs()
        / positions["before_mean_lux"] * 100
    )
    positions["exceeds_5_percent"] = positions["absolute_percent_change"] > 5

    results = []

    for lighting in ["low", "med", "high"]:

        for scope in ["all", "object_present"]:

            group = positions[positions["lighting_condition"] == lighting]

            if scope == "object_present":
                group = group[group["position"] != 11]

            values = group[reading_columns].to_numpy(dtype=float).flatten()

            results.append({
                "lighting_condition": lighting,
                "scope": scope,
                "n_position_blocks": len(group),
                "n_lux_readings": len(values),
                "mean_lux": group["mean_lux"].mean(),
                "min_block_mean_lux": group["mean_lux"].min(),
                "max_block_mean_lux": group["mean_lux"].max(),
                "std_block_mean_lux": group["mean_lux"].std(),
                "min_reading_lux": values.min(),
                "max_reading_lux": values.max(),
                "std_reading_lux": values.std(ddof=1),
                "max_absolute_percent_change": group["absolute_percent_change"].max(),
                "blocks_exceeding_5_percent": int(group["exceeds_5_percent"].sum())
            })

    return positions, pd.DataFrame(results)

# Create a summary of the dataset, grouped by lighting condition, position, position name, object orientation, and object presence.
def create_dataset_summary(image_data):

    return image_data.groupby(
        ["lighting_condition", "position", "position_name", "object_orientation", "object_present"],
        dropna=False
    ).size().reset_index(name="unique_images")


#################### EXECUTION ORDER ##################################

# Calculate order comparison statistics for two groups of trials, including permutation tests and bootstrap confidence intervals.

# Calculate order comparison statistics for a single metric between two groups of trials.
def calculate_order_comparison(first, second, rng):

    # Trials in the two order groups are different trials, not paired.
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)

    observed = first.mean() - second.mean()
    combined = np.concatenate([first, second])

    allocations = np.array(list(combinations(range(len(combined)), len(first))))
    group_sums = combined[allocations].sum(axis=1)
    permuted = group_sums / len(first) - (combined.sum() - group_sums) / len(second)

    first_indices = rng.integers(0, len(first), size=(BOOTSTRAP_SAMPLES, len(first)))
    second_indices = rng.integers(0, len(second), size=(BOOTSTRAP_SAMPLES, len(second)))
    difference_ci = calculate_interval(
        first[first_indices].mean(axis=1) - second[second_indices].mean(axis=1)
    )

    return {
        "n_group_1_trials": len(first),
        "n_group_2_trials": len(second),
        "group_1_mean": first.mean(),
        "group_2_mean": second.mean(),
        "difference_group_1_minus_group_2": observed,
        "test_statistic": observed,
        "statistic_definition": "difference in group means",
        "observation_unit": "complete trial",
        "permutation_count": len(allocations),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "difference_ci_low": difference_ci[0],
        "difference_ci_high": difference_ci[1],
        "p_value": calculate_p_value(observed, permuted),
        "test": "exploratory exact independent-group permutation",
        "paired": False,
        "ci_method": "95% independent-group trial percentile bootstrap",
        "interpretation": "Order association only; alternating order is not randomized and time or session conditions may confound the comparison."
    }

# Create execution order statistics for all metrics, comparing the order in which methods were run within trials.
def create_execution_order_statistics(trial_data, rng):

    results = []

    for metric in PERFORMANCE_METRICS:

        for method in METHODS:

            group = trial_data[trial_data["method"] == method]
            first = group.loc[group["starting_method"] == method, metric]
            second = group.loc[group["starting_method"] != method, metric]

            results.append({
                "metric": metric,
                "comparison": method,
                "group_1": "method ran first",
                "group_2": "method ran second",
                **calculate_order_comparison(first, second, rng)
            })

        # Compare the within-trial OpenCV-YOLO gap between order groups.
        paired = trial_data.pivot(index=["trial", "starting_method"], columns="method", values=metric)
        gap = (paired["openCV"] - paired["yolo"]).reset_index(name="difference")

        results.append({
            "metric": metric,
            "comparison": "OpenCV minus YOLO within trial",
            "group_1": "OpenCV-first trials",
            "group_2": "YOLO-first trials",
            **calculate_order_comparison(
                gap.loc[gap["starting_method"] == "openCV", "difference"],
                gap.loc[gap["starting_method"] == "yolo", "difference"], rng
            )
        })

    return calculate_holm(pd.DataFrame(results))


############################## OUTPUT #########################################

if __name__ == "__main__":

    rng = np.random.default_rng(RANDOM_SEED)

    trial_data, image_data, trial_checks = load_all_trials()

    performance_statistics = create_performance_statistics(trial_data, rng)
    accuracy_statistics, accuracy_sensitivity = create_accuracy_statistics(image_data, rng)
    mcnemar_statistics = create_mcnemar_statistics(image_data)
    execution_order = create_execution_order_statistics(trial_data, rng)

    detection_summary = create_detection_summary(image_data)
    lux_by_position, lux_summary = create_lux_statistics(image_data)
    dataset_summary = create_dataset_summary(image_data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "trial_verification.csv": trial_checks,
        "verified_detection_results.csv": image_data,
        "detection_summary.csv": detection_summary,
        "performance_statistics.csv": performance_statistics,
        "accuracy_statistics.csv": accuracy_statistics,
        "accuracy_location_sensitivity.csv": accuracy_sensitivity,
        "mcnemar_statistics_exploratory.csv": mcnemar_statistics,
        "execution_order_statistics.csv": execution_order,
        "dataset_summary.csv": dataset_summary,
        "lux_by_position.csv": lux_by_position,
        "lux_summary.csv": lux_summary
    }

    for filename, data in outputs.items():
        data.to_csv(OUTPUT_DIR / filename, index=False)
