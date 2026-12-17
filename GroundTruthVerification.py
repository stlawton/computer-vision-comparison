from pathlib import Path
import csv
import cv2 as cv
import subprocess
import random

# Script to conduct double blind verification of ground-truth bounding boxes.
# Selects random images from each lighting level to have bounding boxes drawn
# Saves the selected images and their bounding boxes for verification purposes.


# Functions for transferring images from the Raspberry Pi to the local machine and vice versa.
def transfer_images(dataset_path, dataset):
    dataset_path.mkdir(parents=True, exist_ok=True)

    subprocess.run(["rsync", "-av", f"slawton@raspberrypi:research_datasets/{dataset}/", str(dataset_path) + "/"],check=True)

# Functions for saving ground-truth measurements to CSV files.
def save_csv(filename, measurements):
    if not measurements:
        return

    filename = Path(filename)

    filename.parent.mkdir(parents=True, exist_ok=True)

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=measurements[0].keys()
        )

        writer.writeheader()
        writer.writerows(measurements)


# Function allowing manual selection of ground-truth bounding boxes.
def select_ground_truth(img):
    # Manually draw rectangle
    x, y, w, h = cv.selectROI("Ground Truth", img, showCrosshair=True, fromCenter=False)

    cv.destroyWindow("Ground Truth")

    if w == 0 or h == 0:
        return None

    return (x, y, x + w, y + h)


# Function for reviewing and optionally modifying ground-truth bounding boxes.
def review_ground_truth(img, reference_bbox):

    current_bbox = reference_bbox

    while True:
        preview = img.copy()

        if current_bbox is not None:
            cv.rectangle(preview, current_bbox[:2], current_bbox[2:], (0, 255, 0), 2)

        cv.imshow("Review", preview)

        # A = accept, R = redraw, N = no object present
        key = cv.waitKey(0) & 0xFF

        if key == ord("a"):
            if current_bbox is not None:
                cv.destroyWindow("Review")
                return current_bbox

        elif key == ord("r"):
            new_bbox = select_ground_truth(img)

            if new_bbox is not None:
                current_bbox = new_bbox

        elif key == ord("n"):
            cv.destroyWindow("Review")
            return None

# Function to select random images for verification, ensuring a balanced representation of lighting conditions and object presence.
def select_random_images(image_paths):

    corrections_path = Path(
        "output/FinalTest/image_label_corrections.csv"
    )

    with open(corrections_path, "r") as file:
        reader = csv.DictReader(file)

        corrections = {
            row["image_id"]: row["corrected_lighting_condition"]
            for row in reader
        }

    random.seed(42)

    selected_images = []

    for lighting in ["low", "med", "high"]:

        object_present = []
        object_absent = []

        for image_path in image_paths:

            image_id = Path(image_path).stem
            position = int(image_id.split("_")[-1])

            lighting_condition = corrections.get(
                image_id, image_id.split("_")[1]
            )

            if lighting_condition == lighting:

                if position == 11:
                    object_absent.append(image_path)
                else:
                    object_present.append(image_path)

        selected_images.extend(
            random.sample(object_present, 20)
        )

        selected_images.extend(
            random.sample(object_absent, 8)
        )

    random.shuffle(selected_images)

    return selected_images

# Function to get the remote project path on the Raspberry Pi.
def get_remote_project_path():

    return subprocess.check_output([
        "ssh",
        "slawton@raspberrypi",
        'dirname "$(readlink -f ~/research_datasets)"'
    ], text=True).strip()

# Function to transfer the lighting corrections CSV from the Raspberry Pi to the local machine.
def transfer_lighting_corrections(project_path):

    destination = Path("output/FinalTest")

    destination.mkdir(parents=True, exist_ok=True)

    subprocess.run([
        "rsync",
        "-avs",
        f"slawton@raspberrypi:{project_path}/"
        "output/FinalTest/image_label_corrections.csv",
        str(destination) + "/"
    ], check=True)

if __name__ == "__main__":

    dataset = "FinalTest"

    dataset_path = Path(f"Datasets/{dataset}")

    project_path = get_remote_project_path()
    transfer_images(dataset_path, dataset)
    transfer_lighting_corrections(project_path)

    image_paths = sorted([str(img) for img in dataset_path.iterdir() if img.is_file() and img.suffix in [".jpg", ".png"]])

    image_paths = select_random_images(image_paths)

    print(f"Selected {len(image_paths)} images")

    selected_images = [
        {"image_id": Path(image_path).stem}
        for image_path in image_paths
    ]

    csv_path = Path(f"output/{dataset}/ground_truth/verification/ground_truth_verification.csv")
    
    if csv_path.exists():
        raise FileExistsError("Verification annotations already exist.")

    save_csv(
        Path(f"output/{dataset}/ground_truth/verification/selected_images.csv"),
        selected_images
    )

    measurements = []

    # Iterate over each image to review and record ground-truth bounding boxes.
    for image_path in image_paths:
        img = cv.imread(str(image_path))

        approved_bbox = review_ground_truth(img, None)

        if approved_bbox is None:
            object_present = False
            coordinates = [None, None, None, None]
        else:
            object_present = True
            coordinates = list(approved_bbox)

        measurements.append({
            "image_id": Path(image_path).stem,
            "object_present": object_present,
            "gt_x1": coordinates[0],
            "gt_y1": coordinates[1],
            "gt_x2": coordinates[2],
            "gt_y2": coordinates[3]
        })

    save_csv(csv_path, measurements)



