import cv2
import numpy as np
from PIL import Image
import os

# Path for face image database
path = 'static/faces'

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def is_blurry(image, threshold=100.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

def getImagesAndLabels(path):
    faceSamples = []
    ids = []

    # Walk through all subfolders (students)
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                imagePath = os.path.join(root, file)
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

                for (x, y, w, h) in faces:
                    faceSamples.append(gray[y:y+h, x:x+w])
                    # Student folder name as ID
                    student_name = os.path.basename(root)
                    ids.append(student_name)

    return faceSamples, ids


print("⏳ Training faces. This may take a few seconds ...")
faces, ids = getImagesAndLabels(path)

if len(faces) == 0:
    print("❌ No valid images found for training! Please check dataset.")
else:
    recognizer.train(faces, np.array([hash(name) % 1000 for name in ids]))
    recognizer.write('trainer.yml')
    print(f"✅ {len(np.unique(ids))} student(s) trained successfully. Model saved as trainer.yml")

