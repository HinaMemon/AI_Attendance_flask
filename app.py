from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import os
import csv
import numpy as np
from datetime import datetime

app = Flask(__name__)

faces_dir = "static/faces"
os.makedirs(faces_dir, exist_ok=True)
camera = cv2.VideoCapture(0)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

attendance_file = "attendance.csv"
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "DateTime", "Status"])

# =============== TRAINING FUNCTION =================
def train_faces():
    faces, ids = [], []
    for person_name in os.listdir(faces_dir):
        person_path = os.path.join(faces_dir, person_name)
        if not os.path.isdir(person_path):
            continue

        for filename in os.listdir(person_path):
            path = os.path.join(person_path, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            ids.append(hash(person_name) % 1000)

    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        recognizer.save("trainer.yml")
        print("[INFO] Model trained successfully with", len(set(ids)), "faces.")
    else:
        print("[WARN] No faces found for training.")

# =============== ATTENDANCE MARKING =================
def mark_attendance(name):
    today = datetime.now().date()
    already_marked = False

    with open(attendance_file, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row and row[0] == name:
                record_date = datetime.strptime(row[1], "%Y-%m-%d %H:%M:%S").date()
                if record_date == today:
                    already_marked = True
                    break

    if not already_marked:
        with open(attendance_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Present"])
        print(f"✅ Attendance marked for {name}")
    else:
        print(f"ℹ️ {name} already marked present today.")

# =============== VIDEO STREAM =================
def gen_frames(recognize=False):
    if recognize:
        if not os.path.exists("trainer.yml"):
            train_faces()
        recognizer.read("trainer.yml")

    while True:
        success, frame = camera.read()
        if not success:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]

            if recognize:
                id_, conf = recognizer.predict(roi_gray)
                name = None
                for folder_name in os.listdir(faces_dir):
                    if hash(folder_name) % 1000 == id_:
                        name = folder_name
                        break

                if name and conf < 80:
                    cv2.putText(frame, name, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    mark_attendance(name)
                else:
                    cv2.putText(frame, "Unknown", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Capturing...", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# =============== ROUTES =================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name'].strip()
        if name:
            path = os.path.join(faces_dir, name)
            os.makedirs(path, exist_ok=True)
            cam = cv2.VideoCapture(0)
            count = 0
            while count < 10:
                ret, frame = cam.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    count += 1
                    cv2.imwrite(f"{path}/{name}_{count}.jpg", gray[y:y+h, x:x+w])
                    cv2.imshow("Capturing", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if count >= 10:
                    break
            cam.release()
            cv2.destroyAllWindows()
            train_faces()
            return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(recognize=True),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
