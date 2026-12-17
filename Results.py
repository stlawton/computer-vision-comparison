import csv

# Saves a list of measurement dictionaries to a CSV file.
# Each dictionary should have the same keys, which will be used as column headers.

def save_csv(filename, measurements):

    if not measurements:
        return

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=measurements[0].keys()
        )

        writer.writeheader()
        writer.writerows(measurements)