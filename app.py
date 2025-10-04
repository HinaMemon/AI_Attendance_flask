import cv2
import numpy as np
from flask import Flask, render_template, Response
import datetime

app = Flask(__name__)

# Load pre-trained face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")  # trained model load karo

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Attendance record
attendance = {}

# Video stream generator
def gen_frames():
    cam = cv2.VideoCapture(0)  # webcam kholna

    while True:
        success, frame = cam.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                id_, conf = recognizer.predict(roi_gray)

                if conf < 60:  # 60 threshold rakha recognition ke liye
                    name = f"Student {id_}"
                    status = "Present"
                else:
                    name = "Unknown"
                    status = "Absent"

                # Attendance dict update
                attendance[name] = {
                    "status": status,
                    "time": datetime.datetime.now().strftime("%H:%M:%S")
                }

                # Face pe rectangle aur text
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} - {status}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cam.release()


@app.route('/')
def index():
    return render_template('index.html', attendance=attendance)


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)
