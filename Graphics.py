from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ANALYSIS_DIR = Path(__file__).resolve().parent / "output" / "FinalTest" / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"
TRIALS = range(1, 11)
METHODS = {"openCV": "OpenCV", "yolo": "YOLO26n"}
LIGHTING = {"low": "Low", "med": "Medium", "high": "High"}


def load_results():
    trial_frames = []
    position_frames = []

    for trial in TRIALS:
        trial_dir = ANALYSIS_DIR / f"trial{trial}"
        trial_frames.append(pd.read_csv(trial_dir / "trial_summary.csv"))
        position_frames.append(pd.read_csv(trial_dir / "position_summary.csv"))

    trial_data = pd.concat(trial_frames, ignore_index=True)
    position_data = pd.concat(position_frames, ignore_index=True)

    if trial_data.duplicated(["trial", "method"]).any():
        raise ValueError("Duplicate trial/method rows in trial summaries")

    if position_data.duplicated(["trial", "position", "lighting_condition"]).any():
        raise ValueError("Duplicate trial/position/lighting rows")

    return trial_data, position_data


def save_figure(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_by_trial(data, column, title, ylabel, filename, log_scale=False):
    fig, ax = plt.subplots(figsize=(10, 5))

    for method, label in METHODS.items():
        subset = data[data["method"] == method].sort_values("trial")
        if subset.empty:
            raise ValueError(f"No trial data for {method}")

        ax.plot(subset["trial"], subset[column], marker="o", label=label)

    trial_numbers = sorted(data["trial"].unique())
    ax.set_xticks(trial_numbers)
    ax.set_xticklabels([
        f"{trial}\n{'O' if trial % 2 else 'Y'}"
        for trial in trial_numbers
    ])
    ax.set_xlabel("Trial (O = OpenCV ran first; Y = YOLO ran first)")
    ax.set_ylabel(ylabel + (" — log scale" if log_scale else ""))
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    if log_scale:
        ax.set_yscale("log")
    if column in {"avg_iou", "f1"}:
        ax.set_ylim(0, 1.05)

    save_figure(fig, filename)


def plot_position_iou(data, lighting):
    subset = data[
        (data["lighting_condition"] == lighting)
        & (data["position"].between(1, 10))
    ]

    positions = (
        subset.groupby("position", as_index=False)[
            ["avg_IOU_openCV", "avg_IOU_yolo"]
        ]
        .mean()
        .sort_values("position")
    )
    if positions["position"].nunique() != 10:
        raise ValueError(f"Expected 10 object positions for {lighting}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        positions["position"], positions["avg_IOU_openCV"],
        marker="o", label="OpenCV"
    )
    ax.plot(
        positions["position"], positions["avg_IOU_yolo"],
        marker="o", label="YOLO26n"
    )

    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Position (1–5 vertical; 6–10 horizontal)")
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"IoU by Position — {LIGHTING[lighting]} Lighting (All Trials)")
    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(fig, f"position_iou_{lighting}.png")


def main():
    trial_data, position_data = load_results()

    plot_by_trial(
        trial_data, "avg_iou", "Mean IoU by Trial", "Mean IoU",
        "trial_mean_iou.png"
    )
    plot_by_trial(
        trial_data, "f1", "Detection F1 Score by Trial", "F1 score",
        "trial_f1.png"
    )

    plot_by_trial(
        trial_data, "avg_processing_ms", "Processing Latency by Trial",
        "Mean processing latency (ms)", "trial_processing_latency.png",
        log_scale=True
    )
    plot_by_trial(
        trial_data, "avg_end_to_end_ms", "End-to-End Latency by Trial",
        "Mean end-to-end latency (ms)", "trial_end_to_end_latency.png",
        log_scale=True
    )

    plot_by_trial(
        trial_data, "avg_cpu_percent", "CPU Utilization by Trial",
        "Mean process CPU utilization (%)", "trial_cpu.png"
    )
    plot_by_trial(
        trial_data, "avg_memory_mb", "Memory Usage by Trial",
        "Mean process memory (MB)", "trial_memory.png",
        log_scale=True
    )
    plot_by_trial(
        trial_data, "avg_temperature_c", "Temperature by Trial",
        "Mean CPU temperature (°C)", "trial_temperature.png"
    )

    for lighting in LIGHTING:
        plot_position_iou(position_data, lighting)

    print(f"Saved 10 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

