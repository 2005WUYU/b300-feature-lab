"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
背景：512词的4096个槽位需要12位行号，BM16还要能表达16这一计数。
前因：只测64词会漏掉高位截断和片表容量错误，导入绑定也不应要求空闲GPU。
过程：在CPU复算设备扫描与每个字节的去向，按需只读动态库符号和首层主权重。
后果：在不启动CUDA的情况下检查片表、权重重排、内存预算和绑定接口。
"""
import argparse
import ctypes as ct
from itertools import accumulate
import json
import os
from pathlib import Path
import random
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_whitebox_engine"))
import torch
import b300_ep_fp8 as fp


def scan(counts: list[int], tokens: int, bm: int) -> None:
    """背景：片表两半各32个专家。前因：第二个Warp必须加上首个Warp的总片数。
    过程：按设备的5轮移位加法独立计算起点，按位拆解绑定给出的描述字。
    后果：逐行核对完整覆盖和零尾部，检查计数16与最高专家63不会改变行号。
    """
    ends = list(accumulate(counts))
    words = fp.expected_descriptors(ends, tokens, bm)
    sizes = [(n + bm - 1) // bm for n in counts]
    sums = sizes.copy()
    for d in (1, 2, 4, 8, 16):
        sums = [v + (sums[i - d] if i % 32 >= d else 0) for i, v in enumerate(sums)]
    covered = 0
    for expert, n in enumerate(counts):
        first = sums[expert] - sizes[expert] + (sums[31] if expert >= 32 else 0)
        for tile in range(sizes[expert]):
            word = words[first + tile]
            got = word & 63, (word >> 6) & 4095, word >> 18
            expected = expert, covered, min(bm, n - tile * bm)
            assert got == expected, f"专家、行或计数错误{got}，预期{expected}"
            covered += got[2]
    jobs = sums[31] + sums[63]
    assert covered == ends[-1] and not any(words[jobs:]), "路由行不完整或尾部有旧描述字"
    assert jobs <= len(words) == fp.tile_capacity(tokens, bm), "片表超出固定容量"


def check_descriptors() -> int:
    """背景：极端路由既可能全空也可能命中所有槽。前因：每专家尾片独立补齐。
    过程：遍历所有词数和两种片宽，再构造所有专家仅剩1行的最坏填充。
    后果：可达的最大表长与最后一行都受测，非法长度和回退偏移须被拒绝。
    """
    rng = random.Random(310)
    tested = 0
    for bm in (8, 16):
        for t in range(1, 513):
            edges = sorted(rng.choices(range(t * 8 + 1), k=63)) + [t * 8]
            counts = [b - a for a, b in zip([0] + edges[:-1], edges, strict=True)]
            scan(counts, t, bm)
            tested += 1
        for t in (64, 128, 256, 512):
            cases = [[0] * 64, [t] * 8 + [0] * 56, [t] * 7 + [t - 1] + [0] * 55 + [1]]
            for counts in cases:
                scan(counts, t, bm)
                tested += 1
            last = max(w for w in fp.expected_descriptors(list(accumulate(cases[-1])), t, bm) if (w & 63) == 63)
            assert last == (1 << 18) | ((t * 8 - 1) << 6) | 63, "末行高位或专家字段丢失"
        worst = [1] * 64
        for i in range((4096 - 64) // bm):
            worst[i % 64] += bm
        scan(worst, 512, bm)
        tested += 1
        full = fp.expected_descriptors(list(accumulate(worst)), 512, bm)
        assert all(full) and len(full) == (568 if bm == 8 else 316), "最坏填充未覆盖整张表"
    for ends, t, bm in (([0] * 64, 0, 8), ([0] * 64, 513, 16), ([0] * 64, 64, 12),
                        ([0] * 63, 64, 8), ([1] + [0] * 63, 64, 16), ([4097] * 64, 512, 16)):
        try:
            fp.expected_descriptors(ends, t, bm)
        except ValueError:
            continue
        raise AssertionError("非法词数、片宽或结束表未被拒绝")
    return tested


def check_packing(k: int) -> None:
    """背景：每8个量化线程重排128列。前因：两处异或方向错误可能恰好互相抵消。
    过程：模拟共享区写入、向量写回及解码线程读取，再单独用绑定逆置换。
    后果：覆盖16个K128分组、4个Warp和两种K，检查每个32字节分片的列对。
    """
    logical = (torch.arange(2048, dtype=torch.int32) % 251).byte()
    scratch = torch.empty_like(logical)
    packed = torch.empty_like(logical)
    for t in range(128):
        g = t // 8
        for j in range(4):
            base = g * 128 + (j ^ (g % 4)) * 32 + (t % 8) * 4
            for half in (0, 1):
                col = t * 16 + half * 8 + 2 * j
                pos = base + 2 * half
                scratch[pos:pos + 2] = logical[col:col + 2]
    for t in range(128):
        src = (t ^ ((t // 8 % 4) << 1)) * 16
        packed[t * 16:t * 16 + 16] = scratch[src:src + 16]
    cols = torch.arange(2048)
    address = cols // 128 * 128 + cols % 8 // 2 * 32 + cols % 128 // 16 * 4 + cols % 16 // 8 * 2 + cols % 2
    assert torch.equal(packed[address], logical), "A片低高半字、线程或K步顺序错误"
    groups = packed.view(1, 2048 // k, k)  # [E,N,K | 1,4,512 | u8 | 一块的4个下投影行或1个上投影行]
    restored = fp.unpack_fp8(groups).view(torch.uint8)  # [E,N,K | 1,4,512 | u8 | 仅比较原始比特]
    assert torch.equal(restored.ravel(), logical), "绑定未能恢复原始K顺序"


def check_activations() -> None:
    """背景：每个激活页有16行，每行16个向量。前因：读片以字节异或，写入以向量异或。
    过程：按线程还原两片的地址，再按每次ldmatrix的32个行首读取。
    后果：每个K32的前后两步各读完整K16，且两组8词无交叉。
    """
    staged = {}
    for m in (0, 1):
        for t in range(128):
            r, part = divmod(t, 16)
            staged[(m * 128 + r * 16 + (r ^ part)) * 16] = (m * 8 + r, part)
    for m in (0, 1):
        for step in range(4):
            for lane in range(32):
                r, part = lane % 8, lane // 8
                base = 16 * (r * 16 + (r ^ part))
                got = staged[(base ^ (step * 64)) + m * 2048]
                assert got == (m * 8 + r, 4 * step + part), "共享地址没有选中目标词和K列"


def check_binding(library: Path | None) -> None:
    """背景：绑定必须可在没有可见GPU时导入。前因：原地刷新可能收到主权重的局部视图。
    过程：验证字节预算和部分重叠拦截，可选核对动态库的三个签名，绝不调用CUDA核。
    后果：EP4与EP8容量和ABI偏差可在正式计时前检出。
    """
    assert not torch.cuda.is_initialized(), "导入绑定时不应初始化CUDA"
    assert fp.storage_bytes() == dict(bf16=16106127360, w_fp8=8053063680, scale=31457280,
                                      shadow=8084520960), "40层EP4字节预算错误"
    assert fp.storage_bytes(32) == {k: v // 2 for k, v in fp.storage_bytes().items()}, "EP8字节预算错误"
    buf = torch.empty(256, dtype=torch.uint8, device="cpu")
    fp._separate((buf[:128],), (buf[128:],))
    try:
        fp._separate((buf[:128],), (buf[64:],))
    except ValueError:
        pass
    else:
        raise AssertionError("刷新未拒绝部分重叠的主权重")
    if library is not None:
        lib = fp.bind_fp8(library)
        for entry, count in ((lib.quant_bf16_to_fp8_channel, 7), (lib.project_ep_v10, 13), (lib.combine_ep_v10, 7)):
            assert len(entry.argtypes) == count and entry.restype == ct.c_int, "C入口声明与发射参数不匹配"
    assert not torch.cuda.is_initialized(), "CPU自检不应建立CUDA上下文"


def cpu_weight(src: torch.Tensor, sums: list[float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：CPU只需保留当前专家。前因：一次展开全层FP32参考会占用数GiB。
    过程：以FP32除以行刻度，转E4M3FN后重建，累计误差与原数平方和。
    后果：返回主权重、未乘刻度的权重和刻度，供模拟投影后缩放。
    """
    w = src[0].float()  # [N,K | 1024,2048 | f32 | 单专家原列顺序]
    scale = (w.abs().amax(-1) / 448.0).clamp_min(1e-30)
    q = (w / scale[:, None]).to(torch.float8_e4m3fn).float()
    sums[0] += (q * scale[:, None] - w).square().sum().item()
    sums[1] += w.square().sum().item()
    return w, q, scale


def cpu_hidden(both: torch.Tensor) -> torch.Tensor:
    """背景：门控有多次舍入。前因：FP32连续运算会遗漏中间舍入。
    过程：先舍入两个投影和SiLU，乘积再经FP16。后果：两种下投影使用同一个激活。
    """
    g, u = both.bfloat16().chunk(2, -1)  # [M,I | 16,512 | bf16 | 门控与值]
    return (torch.nn.functional.silu(g) * u).float().clamp(-65504, 65504).half().float()


def layer0_reference(folder: Path) -> dict:
    """背景：单次下投影与两次投影累计误差不同。前因：只对照最终结果无法分离两者。
    过程：用真实第0层路由器选槽，分别对照同输入下投影和完整BF16权重路径。
    后果：报告第0分片的CPU数学参考，矩阵乘用FP32，不能代表设备核的实测结果。
    """
    from safetensors import safe_open
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model.layers.0.mlp."
    router, up, down = (prefix + k for k in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"))
    with safe_open(folder / index[router], framework="pt", device="cpu") as src:
        gate = src.get_tensor(router)
    samples, totals = {}, {}
    rng = torch.Generator(device="cpu").manual_seed(2026)
    for t in (64, 128, 256, 512):
        x = gate.new_empty((t, fp.WIDTH)).normal_(0, 0.5, generator=rng)
        ids = torch.nn.functional.linear(x, gate).float().topk(fp.TOP).indices
        samples[t] = (x.half().float(), ids)
        totals[t] = [0.0] * 4
    gu, dn = [0.0, 0.0], [0.0, 0.0]
    with safe_open(folder / index[up], framework="pt", device="cpu") as a, \
            safe_open(folder / index[down], framework="pt", device="cpu") as b:
        for e in range(fp.LOCAL):
            u, qu, su = cpu_weight(a.get_slice(up)[e:e + 1], gu)
            d, qd, sd = cpu_weight(b.get_slice(down)[e:e + 1], dn)
            for t, (x, ids) in samples.items():
                tokens = x[(ids == e).any(dim=1)]
                if not len(tokens):
                    continue
                hidden = cpu_hidden((tokens @ qu.T) * su)
                candidate = ((hidden @ qd.T) * sd).bfloat16().float()
                same = (hidden @ d.T).bfloat16().float()
                baseline = (cpu_hidden(tokens @ u.T) @ d.T).bfloat16().float()
                for j, ref in enumerate((same, baseline)):
                    totals[t][2 * j] += (candidate - ref).square().sum().item()
                    totals[t][2 * j + 1] += ref.square().sum().item()
    weights = dict(gate_up=(gu[0] / gu[1]) ** 0.5, down=(dn[0] / dn[1]) ** 0.5)
    isolated = {t: (a / b) ** 0.5 for t, (a, b, _, _) in totals.items()}
    combined = {t: (a / b) ** 0.5 for t, (_, _, a, b) in totals.items()}
    assert all(abs(v - 0.0252) < 0.003 for v in weights.values()), "首层权重相对L2偏离预期"
    assert all(abs(v - 0.0252) < 0.005 for v in isolated.values()), "同输入下投影相对L2偏离预期"
    assert max(combined.values()) < 0.065, "首层两次投影累计量化误差异常"
    return dict(weights=weights, down_only=isolated, routed_rows=combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M3纯CPU片表、布局与绑定检查")
    parser.add_argument("--library", type=Path, help="仅绑定C符号，不调用设备函数")
    parser.add_argument("--model-dir", type=Path, help="可选首层BF16权重目录")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("CPU检查需要开启断言")
    torch.set_num_threads(1)
    check_binding(args.library)
    check_packing(fp.WIDTH)
    check_packing(fp.INNER)
    check_activations()
    report = dict(descriptor_cases=check_descriptors(), packed_layout=True, activation_layout=True,
                  binding=True, abi=args.library is not None, shadow_bytes=fp.storage_bytes()["shadow"])
    if args.model_dir:
        report["cpu_ref_rel_l2"] = layer0_reference(args.model_dir)
    print(json.dumps(report, allow_nan=False))
