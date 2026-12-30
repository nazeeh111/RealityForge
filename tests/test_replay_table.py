"""Integrity checks using only public summary rows."""

import unittest

from experiments.board import data
from scripts.check_board import FOLDER, check_replay, indexed, table


class ReplayAudit(unittest.TestCase):
    def setUp(self):
        self.names = data.names(False)[1]
        self.info = indexed(table(FOLDER / "diagnostics.csv"), "record")
        self.rows = table(FOLDER / "table.csv")

    def check(self, rows, **opts):
        check_replay(rows, self.names, self.info, **opts)

    def test_sentinels_are_complete_and_dated(self):
        self.check(self.rows)
        first = [r for r in self.rows if r["sentinel"] == "1"]
        self.check(first, sample=True)
        with self.assertRaises(ValueError):
            self.check(first)
        with self.assertRaises(ValueError):
            self.check(self.rows[1:] + self.rows[1:2])

    def test_missing_costs(self):
        self.rows[0].pop("cpu_s")
        with self.assertRaises(ValueError):
            self.check(self.rows)

    def test_corrupt_optional_rows(self):
        for field, value in [
            ("sentinel", "0"),
            ("child_s", "-1"),
            ("status", "6"),
            ("status", "15"),
            ("failed", "1"),
            ("endpoint_mm", "nan"),
            ("peak_endpoint_mm", "0"),
            ("simulated_z_range_m", "-1"),
            ("wire0_mm", "0"),
            ("miss", "3"),
            ("near_fp", "99999"),
            ("tn", "-4"),
            ("delta_mm", "inf"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check([{**self.rows[0], field: value}, *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
