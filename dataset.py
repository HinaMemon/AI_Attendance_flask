import cv2
import os

cam = cv2.VideoCapture(0)
cam.set(3, 640)  # width
cam.set(4, 480)  # height

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Enter user name
face_id = input('\n Enter Student Name and press Enter: ')

print("\n Initializing face capture. Look at the camera ...")

count = 0
dataset_path = "dataset"

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

while True:
    ret, img = cam.read()
    if not ret:
        print("⚠️ Camera not working properly!")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1

        # Crop only face area
        face_img = gray[y:y+h, x:x+w]

        cv2.imwrite(os.path.join(dataset_path, f"{face_id}_{count}.jpg"), face_img)

        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img, f"Capturing {count}", (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('image', img)

    k = cv2.waitKey(100) & 0xff
    if k == 27:  # Press 'ESC' to exit early
        break
    elif count >= 50:  # Take 50 face samples
        break

print("\n Done capturing faces")
cam.release()
cv2.destroyAllWindows()
