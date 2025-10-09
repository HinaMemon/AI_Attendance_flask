import os
from PIL import Image

input_dir = 'static/faces'

for root, dirs, files in os.walk(input_dir):
    for filename in files:
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        file_path = os.path.join(root, filename)
        try:
            img = Image.open(file_path).convert("RGB")  # convert to RGB
            img.save(file_path, "JPEG")
            print(f"✅ Fixed: {file_path}")
        except Exception as e:
            print(f"❌ Failed: {file_path} ({e})")

