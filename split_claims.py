"""Create a fresh evaluation database. Never overwrite an existing dataset."""
from collections import defaultdict
import random
import sqlite3
from pathlib import Path


def normalize(text):
    return " ".join(text.casefold().split())


def partition(rows):
    groups = defaultdict(list)
    for row in rows:
        key = normalize(row["claim"])
        if key:
            groups[key].append(row)
    by_label = defaultdict(list)
    for key in sorted(groups):
        same = groups[key]
        labels = {r["temporal_type"] for r in same}
        if len(labels) == 1:
            by_label[same[0]["temporal_type"]].append(same[0])
    rng = random.Random(42)
    result = []
    for label, cap in [("stable", 800), ("volatile", 800), ("uncertain", 400)]:
        pool = by_label[label]
        rng.shuffle(pool)
        n = min(cap, len(pool))
        if n < 5:
            raise ValueError(f"Insufficient {label} claims")
        for i, row in enumerate(pool[:n]):
            split = "train" if i < 3*n//5 else "validation" if i < 4*n//5 else "test"
            result.append(dict(row, split=split))
    return result


def write_claims(rows, destination):
    data = partition(rows)
    Path(destination).touch(exist_ok=False)
    db = sqlite3.connect(destination)
    try:
        with db:
            db.execute("""CREATE TABLE claims (id INTEGER PRIMARY KEY, claim TEXT UNIQUE,
                temporal_type TEXT, volatility_score REAL, entity_type TEXT,
                ground_truth_date TEXT, source TEXT, split TEXT)""")
            fields = "claim temporal_type volatility_score entity_type ground_truth_date source split".split()
            db.executemany("INSERT INTO claims VALUES (NULL,?,?,?,?,?,?,?)",
                           [tuple(row.get(k) for k in fields) for row in data])
    finally:
        db.close()
    return len(data)


if __name__ == "__main__":
    import sys
    source, output = sys.argv[1:]
    con = sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        print(write_claims([dict(r) for r in con.execute("SELECT * FROM claims")], output))
    finally:
        con.close()
