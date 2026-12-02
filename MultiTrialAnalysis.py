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
    position_summaries = []

    for trial in trials:
        trial_summary, position_summary = load_trial_data(trial)
        trial_summaries.append(trial_summary)
        position_summaries.append(position_summary)

    combined_trial_summary = pd.concat(trial_summaries, ignore_index=True)
    combined_position_summary = pd.concat(position_summaries, ignore_index=True)

    method_summary = combined_trial_summary.drop(columns=["trial"]).groupby("method").mean(numeric_only=True).reset_index()
    overall_position_summary = combined_position_summary.drop(columns=["trial", "position"]).groupby(
        ["position_name", "object_orientation", "lighting_condition"],dropna=False
    ).mean(numeric_only=True).reset_index()

    output_dir = Path("output/FinalTest/analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    overall_position_summary.to_csv(output_dir / "overall_position_summary.csv", index=False)