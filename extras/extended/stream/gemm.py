"""Identical packed FP4 inputs for CuTe DSL K64 and K96 persistent GEMM."""

import os, pathlib, sys, time, json, csv, hashlib, statistics, random, math
import importlib.metadata as packages

root = pathlib.Path(
    packages.distribution("flashinfer-python").locate_file(
        "flashinfer/data/cutlass/examples/python/CuTeDSL/blackwell"
    )
)
sys.path.insert(0, str(root))
import torch, cutlass, cutlass.cute as cute, cutlass.torch as ct
from cutlass.cute.runtime import from_dlpack
import sm103_dense_blockscaled_gemm_persistent as ultra
import dense_blockscaled_gemm_persistent as base
import dense_gemm_persistent as dense
import cuda.bindings.driver as cuda

FP, BF = cutlass.Float4E2M1FN, cutlass.BFloat16


def sf_type(vec):
    return {16: cutlass.Float8E4M3FN, 32: cutlass.Float8E8M0FNU}[vec]


def gen(x, k, vec):
    # E2M1 signed powers of two. Assemble low/high nibbles exactly. Dynamic
    # shape wrapper uses a one-byte tensor per logical nibble, as in cutlass.torch.
    codes = torch.randint(0, 6, (x, k), dtype=torch.uint8, device="cuda")
    lut = torch.tensor([1, 2, 4, 9, 10, 12], dtype=torch.uint8, device="cuda")
    values = torch.tensor([0.5, 1.0, 2.0, -0.5, -1.0, -2.0], dtype=torch.bfloat16, device="cuda")
    nibbles = lut[codes.long()]
    a = torch.empty((x, k), dtype=torch.uint8, device="cuda")
    a.flatten()[: x * k // 2].copy_((nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).flatten())
    scales = torch.randint(0, 2, (x, k // vec), dtype=torch.uint8, device="cuda")
    ref = values[codes.long()].view(x, -1, vec) * (scales + 1).to(torch.bfloat16).unsqueeze(-1)
    raw = 56 + 8 * scales if vec == 16 else 127 + scales
    blocked = raw.view(x // 128, 4, 32, k // vec // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return a, blocked.flatten(), ref.reshape(x, k)


def view(x, dtype, align=16):
    t = from_dlpack(x.unsqueeze(0).permute(1, 2, 0), assumed_align=align)
    t.element_type = dtype
    t.mark_layout_dynamic(leading_dim=1)
    t.mark_compact_shape_dynamic(
        mode=1, stride_order=(2, 0, 1), divisibility=32 if dtype == FP else 8
    )
    return t


def sf_view(x, sf):
    t = from_dlpack(x, assumed_align=16)
    t.element_type = sf
    return t.mark_layout_dynamic(leading_dim=0)


def params(inst, vec, data):
    a, b, sa, sb, da, db, c = data
    m, k = a.shape
    n = b.shape[0]
    sf = sf_type(vec)
    if inst == 64:
        pa, pb, pc, psa, psb = base.construct_cute_pointers(a, b, sa, sb, c, FP, sf, BF)
        return (pa, pb, psa, psb, pc, (m, n, k, 1))
    if inst == 96:
        return view(a, FP), view(b, FP), sf_view(sa, sf), sf_view(sb, sf), view(c, BF, 32)
    return view(da, BF), view(db, BF), view(c, BF, 32)


def compile_kernel(out, inst, vec, group, tn, cl, args, stream, cap=0):
    tile = (128 * group, tn)
    cluster = (group, cl)
    count = cutlass.utils.HardwareInfo().get_max_active_clusters(group * cl)
    out.mkdir(parents=True)
    opt = f"--keep-cubin --keep-ptx --dump-dir {out}"
    if inst == 64:
        g = base.Sm100BlockScaledPersistentDenseGemmKernel(vec, tile, cluster)
    elif inst == 96:
        g = ultra.Sm103BlockScaledPersistentDenseGemmKernel(vec, tile, cluster, True)
    else:
        g = dense.PersistentDenseGemmKernel(cutlass.Float32, group == 2, tile, cluster, True)
    if cap:
        original = g._compute_stages

        def capped(*a, **kw):
            stages = list(original(*a, **kw))
            assert 2 <= cap <= stages[1], stages
            stages[1] = cap
            return tuple(stages)

        g._compute_stages = capped
    if inst == 64:
        f = base.scaled_mm(g, FP, BF, sf_type(vec), "k", "k", "n", count, stream, options=opt)
    else:
        f = cute.compile(g, *args, count, stream, options=opt)
    meta = {
        k: str(v)
        for k, v in vars(g).items()
        if k.startswith(
            ("mma_tiler", "num_", "cta_tile_", "threads_per_cta", "sf_buffers", "tma_copy_bytes")
        )
    }
    print("built", out, meta, flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return f


def inputs(m, n, k, vec):
    torch.manual_seed(73198 + m + n + k)
    a, sa, da = gen(m, k, vec)
    b, sb, db = gen(n, k, vec)
    c = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    return (a, b, sa, sb, da, db, c), da @ db.T


if __name__ == "__main__":
    stream = ct.default_stream()
    vec, group = map(int, sys.argv[1:3])
    data, ref = inputs(1024, 1024, 1536, vec)
    for inst in (96, 64, 16):
        data[-1].fill_(float("nan"))
        args = params(inst, vec, data)
        f = compile_kernel(pathlib.Path(f"pilot{inst}"), inst, vec, group, 256, 1, args, stream)
        f(*args, stream)
        torch.cuda.synchronize()
        d = (data[-1].float() - ref.float()).abs()
        print(inst, "max", d.max(), "mismatches", (d != 0).sum(), flush=True)
