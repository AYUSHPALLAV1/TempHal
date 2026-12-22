import unittest
from split_claims import normalize, partition, write_claims
from uuid import uuid4
from pathlib import Path


class TestClaims(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(claim=f"{label} {i}", temporal_type=label)
                     for label in ("stable", "volatile", "uncertain") for i in range(10)]

    def test_overlap(self):
        data = partition(self.rows + [dict(claim=" Stable   1 ", temporal_type="stable"),
                                      dict(claim="STABLE 2", temporal_type="volatile")])
        keys = [normalize(r["claim"]) for r in data]
        self.assertEqual(len(set(keys)), 29)
        self.assertEqual(len(keys), 29)
        self.assertNotIn("stable 2", keys)
        self.assertEqual({r["split"] for r in data}, {"test","validation","train"})

    def test_repeatable(self):
        self.assertEqual(partition(self.rows), partition(self.rows[::-1]))

    def test_existing_file(self):
        path = Path(f"test-{uuid4()}.db")
        self.addCleanup(path.unlink, missing_ok=True)
        write_claims(self.rows, path)
        with self.assertRaises(FileExistsError):
            write_claims(self.rows, path)
