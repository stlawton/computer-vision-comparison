import pandas as pd
from pathlib import Path

def load_trial_data(trial):
    trial_dir = Path("output/FinalTest/analysis") / f"trial{trial}"
    trial_summary = pd.read_csv(trial_dir / "trial_summary.csv")
    position_summary = pd.read_csv(trial_dir / "position_summary.csv")
    
    return trial_summary, position_summary



if __name__ == "__main__":
    trials = range(1, 11)

    trial_summaries = []
    opencv_start_trial_summaries = []
    yolo_start_trial_summaries = []
    position_summaries = []
    opencv_start_position_summaries = []
    yolo_start_position_summaries = []


    for trial in trials:
        trial_summary, position_summary = load_trial_data(trial)
        trial_summaries.append(trial_summary.copy())
        position_summaries.append(position_summary.copy())

        if trial % 2 == 0:
            trial_summary.insert(0, "starting_method", "yolo")
            position_summary.insert(0, "starting_method", "yolo")
            yolo_start_trial_summaries.append(trial_summary)
            yolo_start_position_summaries.append(position_summary)
        else:
            trial_summary.insert(0, "starting_method", "opencv")
            position_summary.insert(0, "starting_method", "opencv")
            opencv_start_trial_summaries.append(trial_summary)
            opencv_start_position_summaries.append(position_summary)

    combined_trial_summary = pd.concat(trial_summaries, ignore_index=True)
    combined_position_summary = pd.concat(position_summaries, ignore_index=True)
    combined_starting_method_trial = pd.concat(opencv_start_trial_summaries + yolo_start_trial_summaries, ignore_index=True)
    combined_starting_method_position = pd.concat(opencv_start_position_summaries + yolo_start_position_summaries, ignore_index=True)
    
    method_summary = combined_trial_summary.drop(columns=["trial"]).groupby("method").agg(["mean", "std"]).reset_index()
    overall_position_summary = combined_position_summary.drop(columns=["trial", "position"]).groupby(
        ["position_name", "object_orientation", "lighting_condition"],dropna=False
    ).agg(["mean", "std"]).reset_index()

    method_summary.columns = [
    "method" if column[0] == "method"
    else f"{column[0]}_{column[1]}"
    for column in method_summary.columns
]

    overall_position_summary.columns = [
        column[0] if column[1] == ""
        else f"{column[0]}_{column[1]}"
        for column in overall_position_summary.columns
    ]

    trial_summary_by_starting_method = combined_starting_method_trial.drop(columns=["trial"]).groupby(
        ["starting_method", "method"]
    ).agg(["mean", "std"]).reset_index()
    position_summary_by_starting_method = combined_starting_method_position.drop(columns=["trial", "position"]).groupby(
        ["starting_method", "position_name", "object_orientation", "lighting_condition"], dropna=False
    ).agg(["mean", "std"]).reset_index()

    trial_summary_by_starting_method.columns = [
        column[0] if column[1] == ""
        else f"{column[0]}_{column[1]}"
        for column in trial_summary_by_starting_method.columns
    ]

    position_summary_by_starting_method.columns = [
        column[0] if column[1] == ""
        else f"{column[0]}_{column[1]}"
        for column in position_summary_by_starting_method.columns
    ]

    output_dir = Path("output/FinalTest/analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    overall_position_summary.to_csv(output_dir / "overall_position_summary.csv", index=False)
    trial_summary_by_starting_method.to_csv(output_dir / "trial_summary_by_starting_method.csv", index=False)
    position_summary_by_starting_method.to_csv(output_dir / "position_summary_by_starting_method.csv", index=False)