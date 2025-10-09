from flask import Flask, render_template, Response
import cv2
import face_recognition
import os
import numpy as np

app = Flask(__name__)

# Correct path for your dataset
dataset_dir = "static/faces"

# --- SAFER FUNCTION: handles invalid/corrupted images gracefully ---
def load_known_faces():
    known_encodings = []
    known_names = []

    for person_name in os.listdir(dataset_dir):
        person_path = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_path):
            continue

        for filename in os.listdir(person_path):
            file_path = os.path.join(person_path, filename)
            try:
                img = cv2.imread(file_path)
                if img is None:
                    print(f"[WARN] Skipping invalid image: {file_path}")
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encodes = face_recognition.face_encodings(img_rgb)
                if len(encodes) > 0:
                    known_encodings.append(encodes[0])
                    known_names.append(person_name)
                else:
                    print(f"[WARN] No face found in {file_path}, skipped.")
            except Exception as e:
                print(f"[ERROR] Could not process {file_path}: {e}")

    print(f"[INFO] Loaded {len(known_encodings)} faces successfully.")
    return known_encodings, known_names


print("[INFO] Loading known faces...")
known_face_encodings, known_face_names = load_known_faces()

# Initialize webcam
camera = cv2.VideoCapture(0)

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            # Draw box and label
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)



