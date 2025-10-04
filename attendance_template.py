import csv

with open("attendance.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "DateTime", "Status"])

print("✅ attendance.csv created with headers (Name, DateTime, Status)")
