"""Record each recognised person once per day in a CSV file."""
import csv
import os
from datetime import datetime

FIELDS = ["date", "time", "id", "name"]


def mark_attendance(person_id, name, path="attendance.csv", now=None):
    """Append a row unless this ID is already marked today. Return True if added."""
    now = now or datetime.now()
    date = now.strftime("%Y-%m-%d")
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0

    if not is_new:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["date"] == date and row["id"] == str(person_id):
                    return False

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(FIELDS)
        writer.writerow([date, now.strftime("%H:%M:%S"), person_id, name])
    return True
