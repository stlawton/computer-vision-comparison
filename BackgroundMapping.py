import pandas as pd
from pathlib import Path

def create_background_mapping():

    corrections = []

    lighting_ranges = [
        (301, 340, "high"),
        (341, 380, "med"),
        (381, 420, "low")
    ]

    for start, end, lighting in lighting_ranges:
        for image_num in range(start, end + 1):

            corrections.append({
                "image_id": f"FinalTest{image_num:03d}_high_11",
                "corrected_lighting_condition": lighting
            })

    mapping = pd.DataFrame(corrections)

    output_path = Path(
        "output/FinalTest/image_label_corrections.csv"
    )

    mapping.to_csv(output_path, index=False)

if __name__ == "__main__":
    create_background_mapping()