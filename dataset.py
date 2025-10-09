import cv2
import os

name = input("Enter your name: ")
path = f"static/faces/{name}"
os.makedirs(path, exist_ok=True)

cam = cv2.VideoCapture(0)
count = 0

print("[INFO] Starting image capture. Press 'C' to capture image and 'Q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        print("[ERROR] Failed to capture frame from camera.")
        break

    cv2.imshow("Capture - Press 'C' to Capture and 'Q' to Quit", frame)
    key = cv2.waitKey(1) & 0xFF

    # Capture image
    if key == ord('c'):
        img_path = os.path.join(path, f"{name}_{count + 1}.jpg")
        # ✅ Convert to RGB and save as proper 8-bit JPEG
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.imwrite(img_path, cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
        print(f"[INFO] Saved {img_path}")
        count += 1

    # Quit
    elif key == ord('q'):
        print("[INFO] Quitting image capture...")
        break

cam.release()
cv2.destroyAllWindows()
print(f"[INFO] Total images captured: {count}")
