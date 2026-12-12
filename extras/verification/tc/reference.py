"""Host encoding and independent int32 reference for the tcgen05 experiments."""

import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np


def run(cases, *, wrap=False, check_eof=True):
    """Emit stimuli or replay the requested GPU's binary against the same cases."""
    directory = Path(sys.argv[1])
    target = sys.argv[2]
    if target == "prep":
        with (directory / "inputs.bin").open("wb") as data, (directory / "cases.txt").open(
            "w"
        ) as cmd:
            cases(partial(_case, data=data, cmd=cmd, wrap=wrap))
        return

    with (directory / f"gpu{target}.bin").open("rb") as data, (
        directory / f"gpu{target}_checks.csv"
    ).open("w") as stream:
        report = csv.writer(stream)
        report.writerow(
            (
                "case,op,group,n,k,fmt,multi,mode,count,checked,errors,max_diff,"
                "first_m,first_n,expected,got,alternative_errors"
            ).split(",")
        )
        cases(
            partial(
                _case,
                data=data,
                report=report,
                directory=directory,
                wrap=wrap,
                full=len(sys.argv) > 3,
            )
        )
        if check_eof:
            assert not data.read(1), "Unread result bytes after the last case"


def enc(x, bits, fmt):
    raw = (
        {4: 2, 8: 0x38, 16: 0x3F80}[bits]
        + (abs(x) == 2) * {4: 2, 8: 8, 16: 128}[bits]
        + (x < 0) * (1 << (bits - 1))
    )
    if bits == 16 and fmt == 0:
        raw = x.astype("<f2").view("<u2")
    if bits == 8 and fmt == 1:
        raw = 60 + 4 * (abs(x) == 2) + 128 * (x < 0)
    if bits == 4:
        return (raw[:, ::2] + 16 * raw[:, 1::2]).astype("u1")
    return np.ascontiguousarray(raw, dtype="u" + str(bits // 8)).view("u1")


def physical(q, wrap):
    """128-byte swizzle. The cross-boundary experiment starts at byte 96."""
    r, c = np.indices(q.shape)
    if wrap:
        c = (c + 96) % 128
    return r * 128 + (c ^ ((r % 8) * 16))


def _case(
    op,
    g,
    n,
    k,
    bits,
    mode,
    multi=0,
    tail=8,
    seed=1,
    alternate=False,
    *,
    data,
    cmd=None,
    report=None,
    directory=None,
    wrap=False,
    full=False,
):
    fmt = 1 if bits != 8 else 0
    if alternate:
        fmt = 1 - fmt
    m = 128 * g
    name = f"o{op}_g{g}_n{n}_k{k}_{mode}_mc{multi}_p{tail}_s{seed}_f{fmt}"
    rng = np.random.default_rng(29835 + seed)

    def values(r, c):
        return rng.choice(np.array([-2, -1, 1, 2], dtype="i4"), size=(r, c))

    a = values(m, k if op < 7 else k // 2)
    b = values(n, k)
    if mode.startswith("unity"):
        a.fill(1)
        b.fill(1)

    if mode == "unity_negative":
        a.fill(-1)

    # Keep the logical scales separate from their packed TMEM layout.
    defect = mode.split("_")[-1]
    sa, sb = np.ones((m, k), "i4"), np.ones((n, k), "i4")
    extra = np.zeros((g, 3, 16, 128, 4), dtype="u1")
    if op in [4, 5, 6, 9, 10, 11]:
        sfk = {4: 32, 5: 16, 6: 32, 9: 64, 10: 32, 11: 64}[op]
        nv = op in (5, 10)
        for axis, num in enumerate([m, n]):
            sf = rng.integers(1, 3, size=(num, k // sfk), dtype="i4")
            if mode.startswith("unity"):
                sf.fill(1)
            (sa, sb)[axis][:] = np.repeat(sf, sfk, axis=1)
            extra[:, axis] = 0x38 if nv else 127
            if defect == "sf" and not axis:
                sf = sf[np.arange(len(sf)) ^ 1]
            codes = (sf - 1) * 8 + 0x38 if nv else sf + 126
            for rank in range(g):
                v = codes if axis else codes[128 * rank : 128 * rank + 128]
                for j in range(v.shape[1]):
                    for i in range(0, len(v), 32):
                        extra[rank, axis, i // 32 + (j // 4) * max(4, len(v) // 32), :, j % 4] = (
                            np.resize(v[i : i + 32, j], 128)
                        )

    # Expand structured sparse A on the host before encoding its metadata.
    aa = a
    if op >= 7:
        width = 2 if bits == 4 else 1
        ng = k // (4 * width)
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        ids = rng.integers(0, len(pairs), size=(m, ng))
        if mode.startswith("unity"):
            ids.fill(0)
        pair = pairs[ids]
        aa = np.zeros((m, k), "i4")
        for i in range(2 * width):
            np.put_along_axis(
                aa,
                np.arange(ng) * 4 * width + pair[:, :, i // width] * width + i % width,
                a[:, i :: 2 * width],
                axis=1,
            )
        meta = pair[:, :, 0] + 4 * pair[:, :, 1]
        if defect == "meta":
            meta.fill(14)
        extra[:, 2] = 0x44
        for i in range(ng // 2):
            val = (meta[:, 2 * i] + 16 * meta[:, 2 * i + 1]).reshape(g, 128)
            if bits == 16:
                r = np.arange(128)
                lane = r % 8 + (r // 16) * 16 + (i // 2) * 8
                extra[:, 2, 0, lane, i % 2 + 2 * ((r // 8) % 2)] = val
            else:
                extra[:, 2, i // 4, :, i % 4] = val

    # TS variants get A from TMEM. Clear A in SMEM to expose accidental reads.
    if op in (1, 3):
        extra[:, 2, :8] = enc(a, bits, fmt).reshape(g, 128, 8, 4).transpose(0, 2, 1, 3)

    if cmd is not None:
        print(name, op, g, n, k, fmt, multi, tail, file=cmd)
        for rank in range(g):
            for mat in (a, b):
                q = enc(np.split(mat, g)[rank], bits, fmt)
                if mat is a and op in (1, 3):
                    q.fill(0)
                if mat is a and defect == "row":
                    q = q[np.arange(128) ^ 1]
                if defect == "erase":
                    q[:, 32:] = 0
                v = np.zeros(16384 if mat is a else 32768, "u1")
                v[physical(q, wrap)] = q
                v.tofile(data)
            extra[rank].tofile(data)

        return

    # Preserve the unmodified reference before simulating a deliberate defect.
    gold = (aa * sa) @ (b * sb).T
    if wrap:
        if tail in (8, 32):
            aa[:, 64:] = 0
            b[:, 64:] = 0
        if tail == 48:
            for rank in range(g):
                rows = slice(rank * 128, rank * 128 + n // g)
                cols = slice(rank * n // g, (rank + 1) * n // g)
                aa[rows, 64:], b[cols, 64:] = b[cols, 64:].copy(), aa[rows, 64:].copy()
                aa[rank * 128 + n // g : (rank + 1) * 128, 64:] = 0
    if defect == "erase":
        aa[:, 64:] = 0
        b[:, 64:] = 0
    if defect == "row":
        aa = aa[np.arange(m) ^ 1]
    if defect == "sf":
        sa = sa[np.arange(m) ^ 1]
    if defect == "meta":
        aa.fill(0)
        for i in range(2 * width):
            aa[:, 2 * width + i :: 4 * width] = a[:, i :: 2 * width]
    alt = (aa * sa) @ (b * sb).T

    # The untimed initial MMA contributes once even for count=0.
    counts = [0, 1, 3, 8, 16, 32, 64, 128]
    if full:
        counts.extend([4096, 256])
    for count in counts:
        got = (
            np.fromfile(data, dtype="f4", count=m * n)
            .reshape(g, n, 128)
            .transpose(0, 2, 1)
            .reshape(m, n)
        )
        ex = gold * (count + 1)
        diff = got != ex
        errs = int(diff.sum())
        r, c = np.unravel_index(diff.argmax(), diff.shape)
        report.writerow(
            [
                name,
                op,
                g,
                n,
                k,
                fmt,
                multi,
                mode,
                count,
                m * n,
                errs,
                float(abs(got - ex).max()),
                r,
                c,
                ex[r, c],
                got[r, c],
                int((got != alt * (count + 1)).sum()),
            ]
        )
        if count == 0 and (got != alt).any():
            print(name, errs, (r, c), ex[0, :4], got[0, :4])
            np.savez(d / (name + ".npz"), got=got, ex=ex)
