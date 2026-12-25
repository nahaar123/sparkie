import csv
import os
import tempfile
import unittest
from datetime import datetime

from attendance import mark_attendance


class AttendanceTest(unittest.TestCase):
    def test_one_row_per_person_per_day(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.csv")
            morning = datetime(2026, 1, 5, 9, 0)
            self.assertTrue(mark_attendance(1, "Ann", path, morning))
            self.assertFalse(mark_attendance(1, "Ann", path, morning.replace(hour=15)))
            self.assertTrue(mark_attendance(2, "Ben", path, morning))
            self.assertTrue(mark_attendance(1, "Ann", path, morning.replace(day=6)))
            with open(path, newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)


if __name__ == "__main__":
    unittest.main()
