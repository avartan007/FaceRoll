import cv2
import os
import numpy as np
from PIL import Image

# Initialize recognizer and face detector
recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def getImagesAndLabels(path):
    # Get the path of all files in the folder
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faceSamples = []  # Empty list to store face samples
    Ids = []  # Empty list to store corresponding IDs
    
    id_counter = 0  # Initialize a counter for assigning IDs
    
    for imagePath in imagePaths:
        # Check if the file is a valid image
        if imagePath.endswith(".jpg") or imagePath.endswith(".png"):  # Support for PNG files
            print(f"Processing image: {imagePath}")  # Debugging line
            
            # Convert image to grayscale
            pilImage = Image.open(imagePath).convert('L')
            imageNp = np.array(pilImage, 'uint8')
            
            # Assign an ID to the image (sequential ID)
            Id = id_counter
            id_counter += 1  # Increment the ID counter for the next image
            
            # Detect faces in the image
            faces = detector.detectMultiScale(imageNp)
            print(f"Detected {len(faces)} faces in {imagePath}")  # Debugging line
            
            if len(faces) == 0:
                print(f"No faces detected in {imagePath}")  # Debugging line
            else:
                for (x, y, w, h) in faces:
                    faceSamples.append(imageNp[y:y+h, x:x+w])  # Add detected face
                    Ids.append(Id)  # Add corresponding ID
    
    return faceSamples, Ids

# Get images and labels from the 'TrainingImage' folder
faces, Ids = getImagesAndLabels('TrainingImage')

# Check if faces and Ids contain data
if len(faces) == 0 or len(Ids) == 0:
    print("No valid face data found. Make sure you have face images in the TrainingImage folder.")
else:
    # Train the recognizer with collected faces and IDs
    print(f"Training with {len(faces)} face samples.")
    recognizer.train(faces, np.array(Ids))

    # Save the trained model
    recognizer.save('TrainingImageLabel/trainner.yml')
    print("Training complete. Model saved as trainner.yml.")
