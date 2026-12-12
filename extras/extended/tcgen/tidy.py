"""Generate rectangular copies of the segmented raw records."""

import csv, sys
from pathlib import Path

root = Path(sys.argv[1])
for g in (0, 1):
    count = 0
    with (root / f"gpu{g}.curves.csv").open() as src, (root / f"gpu{g}.cases.csv").open(
        "w", newline=""
    ) as dest:
        wr = csv.writer(dest)
        for row in csv.reader(src):
            if row[0].startswith("@"):
                name = row[0][1:]
            elif row[0] == "mode":
                if count == 0:
                    wr.writerow(["gpu", "case"] + row)
            else:
                assert len(row) == 11
                wr.writerow([g, name] + row)
                count += 1
    assert count == 245 * (41 * 17 + 13)
    print("gpu", g, "timing rows", count)
