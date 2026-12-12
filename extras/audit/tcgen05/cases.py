import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--reps", type=int, default=41)
parser.add_argument("--grid", type=int, default=13)
parser.add_argument("--only", default="")
a = parser.parse_args()
bf = 0x3F803F80
fp = 0x3C003C00
v4 = 0x22222222


def byte(x):
    return x * 0x01010101


e4, e5 = byte(0x38), byte(0x3C)


def emit(name, op, fmt, word, k, m=128, n=128, g=1, meta=4, scale=1, bword=None):
    scaled = op in (4, 5, 6, 9, 10, 11)
    nvfp = op in (5, 10)
    sf = byte(0x38 if nvfp else 0x7F) if scaled else 0
    sa = sf if scale == 1 else byte(0x40 if nvfp else 0x80)
    expect = k if op < 7 else k // 2
    if op in (7, 8, 9) and meta == 14:
        expect *= 2
    if scaled:
        expect *= scale
    if name.endswith("_negative"):
        expect *= -1
    if bword is None:
        bword = word
    case = f"{name}_g{g}_m{m}_n{n}_k{k}"
    if a.only and a.only not in case:
        return
    print(
        case,
        op,
        g,
        m,
        n,
        k,
        fmt,
        hex(word),
        hex(bword),
        hex(sa),
        hex(sf),
        hex(meta * 0x11111111),
        expect,
        a.reps,
        a.grid,
    )


for g in (1, 2):
    for m in (128 * g, 64 * g):
        for n in ([128, 8 * g] if a.smoke else [8 * g, 16 * g, 32 * g, 64 * g, 128, 256]):
            if g == 2 and n == 128 and not a.smoke:
                continue
            emit("bf16", 0, 1, bf, 16, m, n, g)
            if not a.smoke:
                emit("fp16", 0, 0, fp, 16, m, n, g)
                emit("e4m3", 2, 0, e4, 32, m, n, g)
                emit("e5m2", 2, 1, e5, 32, m, n, g)
        if g == 2 and not a.smoke:
            for name, op, fmt, w, k in [
                ("bf16", 0, 1, bf, 16),
                ("fp16", 0, 0, fp, 16),
                ("e4m3", 2, 0, e4, 32),
                ("e5m2", 2, 1, e5, 32),
            ]:
                emit(name, op, fmt, w, k, m, 128, g)
    for n in ([128] if a.smoke else [128, 256]):
        m = 128 * g
        for name, op, fmt, w, k in [
            ("bf16_TS", 1, 1, bf, 16),
            ("e4m3_TS", 3, 0, e4, 32),
            ("e5m2_TS", 3, 1, e5, 32),
            ("mx_e4m3", 4, 0, e4, 32),
            ("mx_e5m2", 4, 1, e5, 32),
            ("nvfp4", 5, 1, v4, 64),
            ("nvfp4", 5, 1, v4, 96),
            ("mx_fp4", 6, 1, v4, 64),
            ("sp_bf16", 7, 1, bf, 32),
            ("sp_e4m3", 8, 0, e4, 64),
            ("sp_e5m2", 8, 1, e5, 64),
            ("sp_mx_e4m3", 9, 0, e4, 64),
            ("sp_nvfp4", 10, 1, v4, 128),
            ("sp_mx_fp4", 11, 1, v4, 128),
        ]:
            emit(name, op, fmt, w, k, m, n, g)
            if op in (1, 3):
                emit(
                    name + "_negative",
                    op,
                    fmt,
                    w ^ (0x80008000 if op == 1 else 0x80808080),
                    k,
                    m,
                    n,
                    g,
                    bword=w,
                )
            if op in (7, 8, 9):
                emit(name + "_23", op, fmt, w, k, m, n, g, meta=14)
            if op in (4, 5, 6, 9, 10, 11):
                emit(name + "_scale2", op, fmt, w, k, m, n, g, scale=2)
    if g == 1:
        for fmt, w, name in [(3, byte(8), "e2m3"), (4, byte(12), "e3m2"), (5, byte(0x22), "e2m1")]:
            emit(name, 2, fmt, w, 32)
            emit("mx_" + name, 4, fmt, w, 32)
if not a.smoke:
    for g in (1, 2):
        for n in ([8, 16, 32, 64] if g == 1 else [16, 32, 64]):
            for name, op, fmt, w, k in [
                ("mx_e4m3", 4, 0, e4, 32),
                ("mx_e5m2", 4, 1, e5, 32),
                ("nvfp4", 5, 1, v4, 64),
                ("nvfp4", 5, 1, v4, 96),
                ("mx_fp4", 6, 1, v4, 64),
            ]:
                emit(name, op, fmt, w, k, 128 * g, n, g)
