import sys, csv, collections, re
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])


def read(p):
    with (d / p).open() as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with (d / p).open("w") as f:
        c = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(rows)


def result(p, n):
    return np.fromfile(d / p, dtype="u1").reshape(9, 9, n, 3, 4096)


def data(p):
    return (d / p).read_bytes()


x = result("n8/result.bin", 8)
arr = data("n8/input.bin")
for n in (2, 4, 8):
    assert data(f"n{n}/input.bin") == data(f"n{n}/readback.bin") == arr
    v = result("n%d/result.bin" % n, n)
    assert (v == v[:, :, 0:1]).all()
    print(
        n,
        "different bytes vs 8",
        np.count_nonzero(v[:, :, 0] != x[:, :, 0]),
        "vs width 16",
        np.count_nonzero(v != v[:, :, :, -1:]),
    )
assert data("solo/input.bin") == data("solo/readback.bin") == arr
v = result("solo/result.bin", 8)
assert len(read("solo/trace.csv")) == 81
assert len({r["mc"] for r in read("solo/trace.csv")}) == 1
assert len(re.findall(r"LDGMC.*?0x804", (d / "solo/solo.sass").read_text())) == 9
assert (
    np.all(v[:, :, :, 0, :2052] == 165)
    and np.all(v[:, :, :, 0, 2056:] == 165)
    and np.all(v[:, :, :, 1:] == 165)
)
assert (v == v[:, :, 0:1]).all() and (v[:, ::2] == v[:, 0:1]).all()
solo = v[:, :, 0, 0, 2052:2056]
rows = read("n8/summary.csv")
out = []
for i in range(9):
    for j in range(4):
        r = rows[i * 12 + j]
        t = 2 * j + 1
        assert int(r["step"]) == t
        first = solo[i, 0].tobytes().hex()
        then = solo[i, t].tobytes().hex()
        out.append(
            dict(
                fmt=r["fmt"],
                acc=r["acc"],
                step=t,
                neighbor=r["neighbor"],
                before=first,
                after=then,
                overlaps_intervention=int(r["fmt"] == "fp32"),
                changed=int(first != then),
                matches_warp=int(np.array_equal(solo[i, t], x[i, t, 0, 0, 2052:2056])),
            )
        )
write("solo.csv", out)
other = [r for r in out if not r["overlaps_intervention"]]
print(
    "solo outside modified word",
    sum(r["changed"] for r in other),
    "of",
    len(other),
    "matches",
    sum(r["matches_warp"] for r in out),
    "of",
    len(out),
)
assert all(r["matches_warp"] for r in out)
assert all(
    np.array_equal(
        result("n%d/result.bin" % n, n), np.broadcast_to(x[:, :, :1], (9, 9, n, 3, 4096))
    )
    for n in [2, 4, 8]
)
assert (x == x[:, :, :, -1:]).all()
assert np.all(x[8, :, :, :, : 2048 + 4] == x[8, 0:1, :, :, : 2048 + 4])
print("restored, same member results, verified local inputs")
