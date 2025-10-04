import cv2
import numpy as np
from PIL import Image
import os

# Path for face image database
path = 'dataset'

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def is_blurry(image, threshold=100.0):
    """Check if image is blurry using variance of Laplacian"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

def getImagesAndLabels(path):
    faceSamples = []
    ids = []

    imagePaths = [os.path.join(path,f) for f in os.listdir(path)]
    print(f"🔍 Found {len(imagePaths)} images in dataset folder")

    for imagePath in imagePaths:
        # Open image and convert to grayscale
        img = cv2.imread(imagePath)
        if img is None:
            print(f"⚠️ Skipped empty file: {imagePath}")
            continue

        if is_blurry(img):
            print(f"⚠️ Skipped blurry image: {imagePath}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(gray)
        if len(faces) == 0:
            print(f"⚠️ No face detected in: {imagePath}, skipped")
            continue

        for (x,y,w,h) in faces:
            faceSamples.append(gray[y:y+h, x:x+w])

            # Student name as ID
            filename = os.path.split(imagePath)[-1].split("_")[0]
            ids.append(filename)

    return faceSamples, ids


print("⏳ Training faces. This may take a few seconds ...")

faces, ids = getImagesAndLabels(path)

if len(faces) == 0:
    print("❌ No valid images found for training! Please check dataset.")
else:
    recognizer.train(faces, np.array([hash(name) % 1000 for name in ids]))
    recognizer.write('trainer.yml')
    print(f"✅ {len(np.unique(ids))} student(s) trained successfully. Model saved as trainer.yml")
