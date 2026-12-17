from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

# Script for generating grayscale plots from the FinalTest analysis results.
# Requires StatisticalAnalysis.py to be run first to generate the necessary statistics files.
# Generates five grayscale plots comparing different methods under various lighting conditions.

ROOT = Path(__file__).resolve().parent
ANALYSIS_DIR = ROOT / "output" / "FinalTest" / "analysis"
STATISTICS_DIR = ANALYSIS_DIR / "statistics"
RAW_DIR = ROOT / "output" / "FinalTest"
FIGURES_DIR = ANALYSIS_DIR / "figures" / "grayscale_plots"

TRIALS = range(1, 11)
METHODS = {"openCV": "OpenCV", "yolo": "YOLO26n"}
LIGHTING = {"low": "Low", "med": "Medium", "high": "High"}
COLORS = {"openCV": "0.28", "yolo": "0.92"}
HATCHES = {"openCV": "", "yolo": "////"}
MARKERS = {"openCV": "o", "yolo": "s"}
LINESTYLES = {"openCV": "-", "yolo": "--"}
DPI = 300

# Retain editable text in SVG and embedded TrueType fonts in PDF.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "hatch.linewidth": 0.7,
    "axes.unicode_minus": False
})

#################### LOAD DATA ##################################

def load_results():

    required = [
        "accuracy_statistics.csv", "performance_statistics.csv",
        "verified_detection_results.csv", "trial_verification.csv"
    ]

    for filename in required:

        if not (STATISTICS_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing {filename}. Run StatisticalAnalysis.py first."
            )

    accuracy = pd.read_csv(STATISTICS_DIR / required[0])
    performance = pd.read_csv(STATISTICS_DIR / required[1])
    image_data = pd.read_csv(STATISTICS_DIR / required[2])
    verification = pd.read_csv(STATISTICS_DIR / required[3])

    if len(image_data) != 420 or image_data["image_id"].duplicated().any():
        raise ValueError("Expected 420 distinct verified test images")

    if not verification["raw_results_verified"].all() or len(verification) != 10:
        raise ValueError("Complete raw detection verification before creating figures")

    # Accuracy is evaluated once, not duplicated across ten processing trials.
    accuracy = accuracy[accuracy["object_orientation"] == "all"].copy()

    for lighting in ["all", "low", "med", "high"]:

        for metric in ["mean_iou", "median_iou", "precision", "recall", "f1"]:
            group = accuracy[
                (accuracy["lighting_condition"] == lighting) &
                (accuracy["metric"] == metric)
            ]

            if len(group) != 1:
                raise ValueError(f"Expected one accuracy result for {lighting}, {metric}")

    return accuracy, performance, image_data


# Load latency data grouped by lighting condition for each trial and method.
def load_latency_by_lighting(image_data):

    # Use the corrected lighting labels from the verified image data,
    labels = image_data[["image_id", "lighting_condition"]]
    results = []

    for trial in TRIALS:

        for method in METHODS:

            path = RAW_DIR / f"trial{trial}" / "raw" / f"{method}_latency.csv"
            latency = pd.read_csv(path)

            if len(latency) != 420 or latency["image_id"].duplicated().any():
                raise ValueError(f"Expected 420 unique image timings in {path}")

            if set(latency["image_id"]) != set(labels["image_id"]):
                raise ValueError(f"Unexpected image IDs in {path}")

            latency = latency.merge(labels, on="image_id", validate="one_to_one")

            for lighting, group in latency.groupby("lighting_condition"):

                if len(group) != 140:
                    raise ValueError(f"Unexpected image counts for {lighting}")

                results.append({
                    "trial": trial,
                    "method": method,
                    "lighting_condition": lighting,
                    "images_per_trial": len(group),
                    "avg_processing_ms": group["processing_ms"].mean(),
                    "avg_end_to_end_ms": group["stored_image_end_to_end_ms"].mean()
                })

    return pd.DataFrame(results)


#################### SAVE FIGURES ##################################

def save_figure(fig, filename, data=None):

    # PNG for the manuscript; SVG and PDF for editable/vector originals.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "svg", "pdf"]:
        fig.savefig(
            FIGURES_DIR / f"{filename}.{extension}",
            dpi=DPI, bbox_inches="tight", pad_inches=0.12
        )

    if data is not None:
        data.to_csv(FIGURES_DIR / f"{filename}_data.csv", index=False)

    plt.close(fig)



def format_axis(ax, grid_axis="y"):

    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, linestyle=":", color="0.83", linewidth=0.7)


def add_method_legend(fig, handles=None):

    if handles is None:
        handles = [
            Rectangle((0, 0), 1, 1, facecolor=COLORS[method],
                      hatch=HATCHES[method], edgecolor="black", label=label)
            for method, label in METHODS.items()
        ]

    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01), frameon=False)


def finish_panels(fig, title):

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))


def method_line_handles():

    return [
        Line2D(
            [0], [0], color="black", linestyle=LINESTYLES[method],
            marker=MARKERS[method], markersize=5,
            markerfacecolor="black" if method == "openCV" else "white",
            markeredgecolor="black", label=label
        )
        for method, label in METHODS.items()
    ]


#################### DETECTION PERFORMANCE FIGURES #####################

def get_error(row, method, value_column="value"):

    value = float(row[f"{method}_{value_column}"])
    lower = float(row[f"{method}_ci_low"])
    upper = float(row[f"{method}_ci_high"])

    if not np.isfinite([value, lower, upper]).all():
        raise ValueError("Missing value or confidence interval")

    return value, lower, upper


def draw_interval(ax, x, lower, upper, cap_width=0.045):

    ax.vlines(x, lower, upper, color="black", linewidth=0.85, zorder=5)
    ax.hlines([lower, upper], x - cap_width, x + cap_width,
              color="black", linewidth=0.85, zorder=5)


def plot_accuracy_panel(ax, data, metric, title):

    levels = ["low", "med", "high", "all"]
    subset = data[data["metric"] == metric].set_index("lighting_condition").loc[levels]
    x = np.arange(len(levels))
    width = 0.34

    for i, method in enumerate(METHODS):

        offset = -width / 2 if i == 0 else width / 2
        values = subset[f"{method}_value"].to_numpy()

        ax.bar(x + offset, values, width=width,
               color=COLORS[method], hatch=HATCHES[method],
               edgecolor="black", linewidth=0.7, zorder=3)

        for j, (_, row) in enumerate(subset.iterrows()):
            value, lower, upper = get_error(row, method)
            draw_interval(ax, x[j] + offset, lower, upper)

    ax.set_xticks(x, [LIGHTING.get(level, "Overall") for level in levels])
    ax.set_ylim(0, 1.07)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(title)
    ax.set_ylabel("Score (0–1)")
    format_axis(ax)

# Plot detection performance for different lighting conditions.
def plot_detection_performance(data):

    metrics = ["precision", "recall", "f1"]
    titles = ["Precision", "Recall", "F1 score"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.1))

    for ax, metric, title in zip(axes, metrics, titles):
        plot_accuracy_panel(ax, data, metric, title)

    add_method_legend(fig)
    finish_panels(fig, "Detection performance by illumination")

    plotted = data[
        data["metric"].isin(metrics) &
        data["lighting_condition"].isin(["all", "low", "med", "high"])
    ].copy()

    save_figure(
        fig, "01_detection_performance",
        plotted
    )

# Plot IoU performance for different lighting conditions.
def plot_iou_lighting(data):

    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.1))

    plot_accuracy_panel(axes[0], data, "mean_iou", "Mean IoU")
    plot_accuracy_panel(axes[1], data, "median_iou", "Median IoU")

    add_method_legend(fig)
    finish_panels(fig, "Bounding-box overlap by illumination")

    plotted = data[
        data["metric"].isin(["mean_iou", "median_iou"]) &
        data["lighting_condition"].isin(["all", "low", "med", "high"])
    ].copy()

    save_figure(
        fig, "02_iou_by_illumination",
        plotted
    )


#################### COMPUTATIONAL PERFORMANCE FIGURES #################

def plot_performance_panel(ax, performance, metric, title, ylabel, precision=1):

    row = performance[performance["metric"] == metric]

    if len(row) != 1:
        raise ValueError(f"Expected one performance result for {metric}")

    row = row.iloc[0]
    highest = 0

    for i, method in enumerate(METHODS):

        value, lower, upper = get_error(row, method, "mean")
        highest = max(highest, value, upper)

        ax.bar(i, value, width=0.57, facecolor=COLORS[method],
               edgecolor="black", hatch=HATCHES[method], linewidth=0.7, zorder=3)
        draw_interval(ax, i, lower, upper, 0.055)
        ax.annotate(f"{value:.{precision}f}", (i, max(value, upper)),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 1], list(METHODS.values()))
    ax.set_ylim(0, highest * 1.22)
    format_axis(ax)

# Plot computational performance metrics for different methods.
def plot_latency_fps(performance):

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2))

    metrics = [
        ("avg_processing_ms", "Processing latency", "Mean latency (ms)"),
        ("avg_end_to_end_ms", "Stored-image end-to-end", "Mean latency (ms)"),
        ("fps", "Throughput", "Images per second")
    ]

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        plot_performance_panel(ax, performance, metric, title, ylabel)

    finish_panels(fig, "Processing cost and throughput across ten trials")

    save_figure(
        fig, "03_latency_and_fps",
        performance[performance["metric"].isin([metric[0] for metric in metrics])]
    )

# Plot resource consumption metrics for different methods.
def plot_resources(performance):

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2))

    metrics = [
        ("avg_cpu_percent", "Process CPU utilization", "CPU utilization (%)"),
        ("avg_memory_mb", "Process memory", "Resident memory (MB)"),
        ("avg_temperature_c", "CPU temperature", "Temperature (°C)")
    ]

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        plot_performance_panel(ax, performance, metric, title, ylabel)

    finish_panels(fig, "Resource consumption across ten trials")

    save_figure(
        fig, "04_resource_consumption",
        performance[performance["metric"].isin([metric[0] for metric in metrics])]
    )


#################### TRADE-OFF BETWEEN ACCURACY AND COST #################

# Plot the trade-off between accuracy and processing latency for different methods.
def plot_accuracy_latency_tradeoff(accuracy, latency_data):

    data = accuracy[
        (accuracy["metric"] == "f1") &
        accuracy["lighting_condition"].isin(LIGHTING)
    ].set_index("lighting_condition")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharex=True, sharey=True)
    records = []

    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(TRIALS), size=(5000, len(TRIALS)))

    for ax, lighting in zip(axes, LIGHTING):

        row = data.loc[lighting]
        means = []
        f1_values = []

        for method in METHODS:

            group = latency_data[
                (latency_data["method"] == method) &
                (latency_data["lighting_condition"] == lighting)
            ].sort_values("trial")

            times = group["avg_processing_ms"].to_numpy(dtype=float)

            if len(times) != len(TRIALS):
                raise ValueError("Expected one mean processing time per trial")

            mean = float(times.mean())
            low, high = np.percentile(times[indices].mean(axis=1), [2.5, 97.5])
            f1, f1_low, f1_high = get_error(row, method)

            means.append(mean)
            f1_values.append(f1)

            # Horizontal confidence interval: paired trial bootstrap.
            # Vertical confidence interval: paired position-cluster bootstrap.
            ax.hlines(f1, low, high, color="black", linewidth=0.8)
            ax.vlines(mean, f1_low, f1_high, color="black", linewidth=0.8)
            ax.scatter(mean, f1, marker=MARKERS[method], s=37,
                       facecolor="black" if method == "openCV" else "white",
                       edgecolor="black", zorder=5)
            ax.annotate(f"{f1:.2f}", (mean, f1), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8)

            records.append({
                "lighting_condition": lighting, "method": method,
                "mean_processing_ms": mean,
                "processing_ms_ci_low": low, "processing_ms_ci_high": high,
                "f1": f1, "f1_ci_low": f1_low, "f1_ci_high": f1_high,
                "n_trials": len(times), "unique_images": 140
            })

        ax.plot(means, f1_values, linestyle=":", color="0.55", linewidth=0.8, zorder=1)
        ax.set_title(LIGHTING[lighting])
        ax.set_xscale("log")
        ax.margins(x=0.18)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Processing latency (ms, log)")
        format_axis(ax)

    axes[0].set_ylabel("Pooled F1 score (0–1)")
    add_method_legend(fig, method_line_handles())
    finish_panels(fig, "Detection accuracy versus processing cost")

    save_figure(
        fig, "05_accuracy_latency_tradeoff",
        pd.DataFrame(records)
    )


############################## OUTPUT #########################################

if __name__ == "__main__":

    accuracy, performance, image_data = load_results()
    latency_data = load_latency_by_lighting(image_data)

    plot_detection_performance(accuracy)
    plot_iou_lighting(accuracy)
    plot_latency_fps(performance)
    plot_resources(performance)
    plot_accuracy_latency_tradeoff(accuracy, latency_data)
