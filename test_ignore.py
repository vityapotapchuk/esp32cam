"""Тести «Not a person»: ігноровані місця на кадрі + рамки в журналі.

    .venv/bin/python -m unittest test_ignore
"""
import tempfile
import unittest
from pathlib import Path

import activity
import ignore

SHAPE = (480, 640, 3)
NAMES = {0: "person", 15: "cat"}
CHAIR = [460, 285, 630, 475]          # px — рамка «людини»-крісла з журналу


def norm(b):
    return [b[0] / 640, b[1] / 480, b[2] / 640, b[3] / 480]


class IgnoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        ignore.IGNORE_PATH = Path(self.tmp.name) / "ignore.json"
        ignore._cache.update(mtime=None, items=[])

    def tearDown(self):
        self.tmp.cleanup()

    def test_chair_filtered_low_conf_only(self):
        ignore.add("person", norm(CHAIR))
        raw = [(CHAIR, 0.41, 0),                      # крісло — геть
               ([462, 280, 628, 478], 0.45, 0),       # те саме місце, трохи зсунуте — геть
               (CHAIR, 0.82, 0),                      # справжня людина на кріслі — лишити
               ([100, 100, 250, 470], 0.5, 0),        # людина деінде — лишити
               (CHAIR, 0.41, 15)]                     # кіт на кріслі — інший клас, лишити
        out = ignore.filter_raw(raw, SHAPE, NAMES)
        self.assertEqual([(o[1], o[2]) for o in out], [(0.82, 0), (0.5, 0), (0.41, 15)])

    def test_add_dedup_remove(self):
        a = ignore.add("person", norm(CHAIR))
        b = ignore.add("person", norm([461, 286, 630, 475]))
        self.assertEqual(a["id"], b["id"])
        self.assertEqual(len(ignore.load()), 1)
        self.assertIsNone(ignore.add("person", [0.5, 0.5, 0.5, 0.5]))
        self.assertTrue(ignore.remove(a["id"]))
        self.assertFalse(ignore.remove(a["id"]))
        self.assertEqual(ignore.load(), [])

    def test_no_file_passthrough(self):
        raw = [(CHAIR, 0.41, 0)]
        self.assertEqual(ignore.filter_raw(raw, SHAPE, NAMES), raw)


class ActivityBoxesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        activity.ZONES_PATH = d / "zones.json"
        activity.JOURNAL_DB = d / "j.db"
        activity.SNAP_DIR = d / "snaps"
        activity.GUARD_PATH = d / "home_state.json"
        activity._cache.update(mtime=None, cfg=None)
        self.log = activity.ActivityLog()

    def tearDown(self):
        self.tmp.cleanup()

    def test_appear_and_leave_keep_boxes(self):
        d = {"cls": "person", "conf": 0.41, "box": CHAIR}
        t = 1000.0
        for _ in range(5):
            self.log.update(t, [d], SHAPE)
            t += 0.5
        for _ in range(3):
            self.log.update(t + 25, [], SHAPE)
            t += 1
        rows = activity.db_list(10)
        kinds = {r["kind"]: r for r in rows}
        self.assertIn("appear", kinds)
        self.assertIn("leave", kinds)
        for k in ("appear", "leave"):
            b = kinds[k]["boxes"]
            self.assertEqual(len(b), 1)
            self.assertEqual(b[0]["cls"], "person")
            self.assertAlmostEqual(b[0]["box"][0], 460 / 640, places=3)
        got = activity.db_get(kinds["appear"]["id"])
        self.assertEqual(got["boxes"], kinds["appear"]["boxes"])
        self.assertIsNone(activity.db_get(99999))

    def test_old_db_gets_column(self):
        import sqlite3
        con = sqlite3.connect(activity.JOURNAL_DB)
        con.execute("DROP TABLE IF EXISTS activity_log")
        con.execute("""CREATE TABLE activity_log (id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL, local TEXT NOT NULL, kind TEXT NOT NULL, actor TEXT NOT NULL,
            zone TEXT, duration REAL, count INTEGER, text TEXT NOT NULL, snap TEXT)""")
        con.execute("INSERT INTO activity_log (ts, local, kind, actor, text) VALUES (1, 'x', 'appear', 'person', 'P')")
        con.commit()
        con.close()
        activity.db_init()
        rows = activity.db_list(5)
        self.assertEqual(rows[0]["boxes"], [])


if __name__ == "__main__":
    unittest.main()
