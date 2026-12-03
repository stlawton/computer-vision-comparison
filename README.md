# Raspberry Pi Computer Vision Capstone

Comparative evaluation of traditional computer vision and lightweight machine-learning-based computer vision on a Raspberry Pi 5.

This experiment starts with Camera.py which allows the user to capture the images needed for each dataset. Running the code will prompt the user to enter the number of images to be taken. Then it prompts the user to enter the name of the dataset the images are for. To endure typos and mistakes are avoided please ensure the repository for the dataset already exists, otheriwse the code will return an error. The user will then be prompted to enter the lux value (low, medium, or high) the at the images are being taken at. Once this input is completed, the camera will automatically take the assigned number of images. 

After the testing dataset is captured the user should run the Groundtruth.py script. This script needs to be run on a computer with a display. If the user is remotely accessing the Raspberry Pi, then the Groundtruth.py should be downloaded onto the computer the user is working on. If the user is using an ssh, editing the name of the Pi in the code should allow the user to copy the dataset to the other computer. Run Groundtruth.py and draw a box around the first object and hit enter. The next images will show the box drawn previously. The user can press 'a' to accept the current bounding box, 'r' to redraw the bounding box, or 'n' if there is no object present. When running this script on the training dataset it will also assign a label to the picture. Once the images are saved the user can transfer it back to the Pi. 

Next to run would be TrainYOLO.py, which trains the YOLO26n model on the training dataset found under Datasets/Training. Once yolo26n.pt is installed running the code will save a copy of the trained model.

Once Groundtruth.py has been run on all the datasets and the YOLO model is fine tuned, the user is ready to run the actual experiment. Running OpenCV.py or YOLO.py will prompt the user to enter which dataset and trial to run the script on. Running either of these scripts will also call Performance.py to collect the performance data as the script runs and Results.py will save that data in CSV format. 

After running the trials, the user should run IOU.py next which will calculate the IOU for each image, copy the images and draw both the ground truth and predicted bounding boxes on them, and save the IOU as well as the predictions to a CSV file.

Next the user should run Analysis.py which wiill generate averages for each trial including:
    - averages for each position
    - avergaes for the overall trial
    - a final data dictionary that containes all image specific data and results for each image

After that comes MultiTrialAnalysis which will calculates the averages for each position and each trial across all of the trials conducted by the user. This script also generates CSV files for the averages based on which method was run first during each trial.

Finally run Graphics.py to genreate the graphs of the results. 