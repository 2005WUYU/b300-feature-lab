"""CPU-only independent reference for two positive finite addends on a dyadic grid."""

from pathlib import Path
import argparse, csv, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NBYTES = 8 * 2**20
FORMATS = {"bf16": (2, 7, 127), "fp16": (2, 10, 15), "fp32": (4, 23, 127)}


def save(root, name, rows):
    with open(root / (name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(fmt, root):
    width, m, bias = FORMATS[fmt]
    dtype = "<u%d" % width
    period = 256 // width
    n = NBYTES // width
    unit = 2.0 ** (-6 - m)
    target = np.arange(n) % period == 1
    hist = []
    examples = []
    offsets = []
    summary = []
    hashes = []
    quality = []
    roundclass = []
    pairs = []
    occupancy = []
    onehop = []
    edges = []
    faithful = []

    def load(d, name):
        p = root / d / (fmt + "." + name)
        if p.stat().st_size != NBYTES:
            raise ValueError(p)
        v = np.fromfile(p, dtype=dtype)
        hashes.append(
            dict(
                file=str(p.relative_to(root)),
                size=p.stat().st_size,
                sha256=hashlib.sha256(v).hexdigest(),
            )
        )
        return v

    def decode(bits):
        if fmt == "bf16":
            return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return bits.view("<f%d" % width).astype(np.float64)

    def exact_units(bits):
        x = bits.astype(np.int64)
        expo = (x >> m) - bias
        if not (expo.min() >= -6 and expo.max() <= 4):
            raise ValueError("Invalid exponent")
        return ((x & ((1 << m) - 1)) + (1 << m)) << (expo + 6)

    def ref(a, b):
        # Exact sum in units of 2**(-6-m). The largest possible integer fits in 35 bits.
        s = exact_units(a) + exact_units(b)
        shift = np.searchsorted(1 << np.arange(m, m + 12, dtype=np.int64), s, side="right") - 1
        assert shift.min() >= 1
        q = s >> shift
        remainder = s - (q << shift)
        half = 1 << (shift - 1)
        ties = remainder == half
        inc = (remainder > half) | (ties & ((q & 1) != 0))
        code = (((bias - 6 + shift - 1) << m) + q + inc).astype(dtype)
        # Cross-check via independent float64 decode, addition and rounding.
        exact = decode(a) + decode(b)
        assert np.array_equal(s * unit, exact)
        if fmt == "bf16":
            f = exact.astype("<f4")
            assert np.array_equal(f, exact)
            t = f.view("<u4")
            cross = ((t + 0x7FFF + ((t >> 16) & 1)) >> 16).astype("<u2")
        else:
            cross = exact.astype("<f%d" % width).view(dtype)
        assert np.array_equal(cross, code)
        assert not (code[ties] & 1).any()
        cls = np.select(
            [remainder == 0, ties & inc, ties, remainder > half], [0, 1, 2, 3], default=4
        )
        return code, exact, cls

    def compare(key, actual, reference, scope, mask, exact=None, cls=None):
        # For positive finite results the code difference is the signed number of adjacent representables.
        av = decode(actual)
        rv = decode(reference)
        assert np.isfinite(av).all() and np.isfinite(rv).all() and (av > 0).all() and (rv > 0).all()
        diff = actual.astype("i8") - reference.astype("i8")
        abs_err = np.abs(av - rv)
        rel = abs_err / rv
        sub = diff[mask]
        bad = np.count_nonzero(sub)
        row = {**key, "scope": scope}
        summary.append(
            dict(
                **row,
                n=sub.size,
                different=bad,
                percent=bad * 100 / sub.size,
                below=np.count_nonzero(sub < 0),
                above=np.count_nonzero(sub > 0),
                min_steps=sub.min(),
                max_steps=sub.max(),
                max_abs_steps=np.abs(sub).max(),
                mean_abs_steps=np.abs(sub).mean(),
                max_abs_error=abs_err[mask].max(),
                max_rel_error=rel[mask].max(),
                max_abs_vs_real=np.abs(av[mask] - exact[mask]).max() if exact is not None else ""
            )
        )
        val, num = np.unique(sub, return_counts=True)
        for v, c in zip(val, num):
            hist.append(dict(**row, steps=v, count=c))
        if cls is not None:
            counts = np.bincount(cls[mask], minlength=5)
            mismatch = np.bincount(cls[mask & (diff != 0)], minlength=5)
            for j, name in enumerate(["exact", "tie_up", "tie_down", "above_half", "below_half"]):
                roundclass.append(dict(**row, rounding=name, n=counts[j], different=mismatch[j]))
        if bad:
            for metric, arr in [("steps", np.abs(diff)), ("abs", abs_err), ("relative", rel)]:
                i = int(np.argmax(np.where(mask, arr, 0)))
                examples.append(
                    dict(
                        **row,
                        criterion=metric,
                        index=i,
                        byte_offset=i * width,
                        byte_in_256=i * width % 256,
                        delta_B=(i * width - width + 128) % 256 - 128,
                        a_hex=hex(int(a[i])),
                        b_hex=hex(int(b[i])),
                        b_test_hex=hex(int(b1[i] if key["test"] != "base" else b[i])),
                        actual_hex=hex(int(actual[i])),
                        reference_hex=hex(int(reference[i])),
                        actual=av[i],
                        reference=rv[i],
                        steps=diff[i],
                        abs_error=abs_err[i],
                        relative=rel[i]
                    )
                )
        if scope == "all":
            blocks = diff.reshape(-1, period)
            for i in range(period):
                v = blocks[:, i]
                offsets.append(
                    dict(
                        **key,
                        index_in_256=i,
                        byte_in_256=i * width,
                        delta_B=(i * width - width + 128) % 256 - 128,
                        n=v.size,
                        different=np.count_nonzero(v),
                        below=np.count_nonzero(v < 0),
                        above=np.count_nonzero(v > 0),
                        min_steps=v.min(),
                        max_steps=v.max()
                    )
                )

    allpos = np.ones(n, dtype=bool)
    sets = {}
    for d in ("auto", "ring"):
        a, b, base, changed = [load(d, f) for f in ("a", "b", "base", "changed")]
        sets[d] = a, b, base, changed
        for name, z in [("a", a), ("b", b)]:
            expo = (z.astype("i8") >> m) - bias
            assert int(expo.min()) == -6 and int(expo.max()) == 3
            cnt = np.bincount(expo + 6, minlength=10)
            mant = z & ((1 << m) - 1)
            quality.append(
                dict(
                    mode=d,
                    fmt=fmt,
                    input=name,
                    n=n,
                    exponent_min_count=cnt.min(),
                    exponent_max_count=cnt.max(),
                    mantissas_observed=np.unique(mant).size,
                    possible=1 << m,
                    lsb_ones=np.count_nonzero(mant & 1),
                )
            )
        b1 = b.copy()
        b1[target] = (bias + 4) << m
        assert np.all(decode(b1[target]) == 16.0)
        for test, out, operand in [("base", base, b), ("changed", changed, b1)]:
            gold, truth, cls = ref(a, operand)
            gv = decode(gold)
            lo = gold - (gv > truth).astype(dtype)
            hi = gold + (gv < truth).astype(dtype)
            faithful.append(
                dict(
                    mode=d,
                    fmt=fmt,
                    test=test,
                    exact_sum_points=int((lo == hi).sum()),
                    lo_only=int(((out == lo) & (lo != hi)).sum()),
                    hi_only=int(((out == hi) & (lo != hi)).sum()),
                    out_of_interval=int(((out < lo) | (out > hi)).sum()),
                )
            )
            if test == "base":
                g0 = gold
            else:
                assert np.array_equal(gold[~target], g0[~target])
                for k in ("target", "untouched"):
                    chosen = target if k == "target" else ~target
                    moved = chosen & (base != changed)
                    edges.append(
                        dict(
                            mode=d,
                            fmt=fmt,
                            scope=k,
                            targets=int(chosen.sum()),
                            output_changed=int(moved.sum()),
                            reference_same=int(((gold == g0) & chosen).sum()),
                            unchanged_when_reference_changed=int(
                                (chosen & (gold != g0) & (base == changed)).sum()
                            ),
                            changed_when_reference_same=int((moved & (gold == g0)).sum()),
                            corrected=int((moved & (base != g0) & (changed == gold)).sum()),
                            new_mismatch=int((moved & (base == g0) & (changed != gold)).sum()),
                            wrong_both=int((moved & (base != g0) & (changed != gold)).sum()),
                        )
                    )
            for scope, mask in [("all", allpos), ("target", target), ("untouched", ~target)]:
                compare(dict(mode=d, fmt=fmt, test=test), out, gold, scope, mask, truth, cls)
        touched = changed != base
        effect = touched & ~target
        block = np.count_nonzero(effect.reshape(-1, period), axis=1)
        for k, c in enumerate(np.bincount(block)):
            if c:
                occupancy.append(dict(mode=d, fmt=fmt, n_untouched_changed=k, blocks=c))
        loc = np.flatnonzero(np.any(effect.reshape(-1, period), axis=0))
        rel = (loc * width - width + 128) % 256 - 128
        onehop.append(
            dict(
                mode=d,
                fmt=fmt,
                period=period,
                blocks=n // period,
                targets_changed=int(touched[target].sum()),
                nontargets_changed=int(effect.sum()),
                affected_blocks=np.count_nonzero(block),
                max_untouched_per_block=block.max(),
                distinct_nontarget_positions=len(loc),
                nearest_delta_B_min=rel.min() if len(loc) else "",
                nearest_delta_B_max=rel.max() if len(loc) else "",
                affected_positions_B=" ".join(str(int(x)) for x in width * loc),
            )
        )
        for scope, mask in [("all", allpos), ("target", target), ("untouched", ~target)]:
            compare(dict(mode=d, fmt=fmt, test="changed_minus_base"), changed, base, scope, mask)
    a, b, base, changed = sets["auto"]
    a2, b2, base2, changed2 = sets["ring"]
    same_a = np.array_equal(a, a2)
    same_b = np.array_equal(b, b2)
    pairs.append(dict(fmt=fmt, n=n, same_a=same_a, same_b=same_b))
    if same_a and same_b:
        for test, x, y in [("base", base, base2), ("changed", changed, changed2)]:
            for scope, mask in [("all", allpos), ("target", target), ("untouched", ~target)]:
                compare(dict(mode="auto_minus_ring", fmt=fmt, test=test), x, y, scope, mask)
    return dict(
        summary=summary,
        hist=hist,
        offsets=offsets,
        extremes=examples,
        inputs=quality,
        rounding=roundclass,
        hashes=hashes,
        pairs=pairs,
        blocks=occupancy,
        neighbors=onehop,
        transitions=edges,
        faithful=faithful,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with auto/ and ring/ arrays")
    root = parser.parse_args().directory
    if not __debug__:
        parser.error("Run without -O so all numeric checks are active")
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(verify, FORMATS, [root] * len(FORMATS)))
    for key in data[0]:
        rows = [v for d in data for v in d[key]]
        if rows:
            save(root, key, rows)
    for d in data:
        for r in d["summary"]:
            if r["mode"] in ("auto", "ring") and (
                (r["scope"] == "all" and r["test"] != "changed_minus_base")
                or (r["scope"] == "untouched" and r["test"] == "changed_minus_base")
            ):
                print(
                    *(
                        r[k]
                        for k in (
                            "mode",
                            "fmt",
                            "test",
                            "scope",
                            "n",
                            "different",
                            "min_steps",
                            "max_steps",
                            "max_abs_error",
                            "max_rel_error",
                        )
                    )
                )
