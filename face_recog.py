import csv
import os
from datetime import datetime

def mark_attendance(name, csv_path="attendance.csv"):
    today_date = datetime.now().date()  # sirf date part
    already_marked = False

    # Agar file exist karti hai to pehle check karo
    if os.path.exists(csv_path):
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                if len(row) >= 3:
                    recorded_name, recorded_datetime, recorded_status = row
                    try:
                        recorded_date = datetime.strptime(recorded_datetime, "%Y-%m-%d %H:%M:%S").date()
                        if recorded_name == name and recorded_date == today_date:
                            already_marked = True
                            break
                    except:
                        continue

    # Agar abhi tak mark nahi hua to likho
    if not already_marked:
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Present"])
        print(f"✅ Attendance marked for {name}")
    else:
        print(f"ℹ️ {name} is already marked Present today.")
