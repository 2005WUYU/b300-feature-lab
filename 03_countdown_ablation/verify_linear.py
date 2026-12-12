"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：单个MLP投影无法覆盖DeltaNet的1024列、单头K/V的256列和非整块词数。
前因：训练dW的内积长度来自批次，dX必须使用转置刻度，随机梯度两方向还依赖随机流。
过程：读取4B真实TP4分片，对六种形状、三种量化规则分别用原生乘法与显式解码核验自动微分。
后果：测试涵盖尾部补零、梯度随机性和采样刷新，误差仅相对同一份量化输入计算。
"""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ablation import DENSE, model_ladder
from b300_fp4_train import decode, paired, products
from b300_infer import load_text
from b300_linear import MODES, Projections, TrainLinear, create_projections, keys, linear, refresh, verify_refresh
from b300_tp import partition
from prepare_assets import LAB, check_storage


def run(x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, plan: Projections, seed: int) -> dict:
    """背景：梯度随机转换的密钥由本卡CUDA生成器提供。
    前因：使用不同随机字比较后端会混入两次量化差异。
    过程：每次执行前在隔离测试进程设置同一随机种子，再显式提供确定的上游梯度。
    后果：三路输出可与独立打包和原生scaled_mm直接比较。
    """
    torch.manual_seed(seed)
    y = TrainLinear.apply(x, w, replace(plan, counts=Counter()))
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    return dict(y=y.detach(), dx=dx, dw=dw)


def check(x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, plan: Projections) -> dict:
    """背景：257个有效行补至512，尾部255行不应改变梯度。
    前因：只对比前向输出无法检查两份转置和随机舍入。
    过程：比较白盒与原生自动微分，用独立FP32解码矩阵乘另算参考，换种子验证前向确定性。
    后果：数值误差限包含输出的BF16舍入，并单列与原生不同的元素数量。
    """
    white = run(x, w, dy, plan, 2026)
    native = run(x, w, dy, replace(plan, backend="native"), 2026)
    other = run(x, w, dy, plan, 2027)
    torch.manual_seed(2026)
    extra = -x.size(0) % 256
    key = plan.seed if plan.cfg.use_wgrad_hadamard_16x16 else None
    pack = {"x": paired(F.pad(x.detach(), (0, 0, 0, extra)), "activation", plan.cfg, plan.lib, key=key),
            "w": paired(w.detach(), "weight", plan.cfg, plan.lib),
            "dy": paired(F.pad(dy, (0, 0, 0, extra)), "gradient", plan.cfg, plan.lib, True, key=key)}
    if key is not None:
        original = replace(plan, cfg=model_ladder(DENSE)["v7"])
        base = run(x, w, dy, original, 2026)
        assert torch.equal(white["y"], base["y"]) and torch.equal(white["dx"], base["dx"]), "变换误改前向或输入梯度"
        assert not torch.equal(white["dw"], base["dw"]), "权重梯度未执行变换"
        changed = run(x, w, dy, replace(plan, seed=2027), 2026)
        assert all(torch.equal(white[t], changed[t]) for t in ("y", "dx")), "符号种子改变了原向路径"
        assert not torch.equal(white["dw"], changed["dw"]), "符号种子没有进入dW"
    if plan.cfg.use_weight_2d_16x16_scale:
        assert torch.equal(decode(pack["w"][0]).T, decode(pack["w"][1])), "2D量化转置不一致"
    report = {}
    for tag, (a, b) in products(pack).items():
        out = white[tag]
        ref = (decode(a) @ decode(b).T)[:out.size(0)]
        err = ((out.float() - ref).norm() / ref.norm()).item()
        delta = ((out.float() - native[tag].float()).norm() / ref.norm()).item()
        assert err < 0.003 and delta < 0.001, f"{tag}与显式参考或原生乘法不符{err}和{delta}"
        changed = (other[tag] != out).sum().item()
        expected = tag != "y" and plan.cfg.use_bwd_stochastic_rounding_cvtrs
        assert bool(changed) == expected, f"{tag}两组随机流的差异不合预期"
        report[tag] = dict(decoded_relative_l2=err, native_relative_l2=delta, random_changed=changed,
                           native_unequal=(out != native[tag]).sum().item())
    return report


@torch.no_grad()
def check_scale(plan: Projections) -> dict:
    """背景：解码只看到64行，训练激活可能包含别的高峰值词。
    前因：增益变动会影响相同16个数的块刻度和最终值，次正规刻度更容易丢失精度。
    过程：固定前128行，后附峰值48的相邻行，分别核验原向与转置方向，再放入极小块。
    后果：对可正规表示的刻度要求解码值完全一致，故意跨入下溢区的块必须能观察到差异。
    """
    x = torch.randn((128, 2560), dtype=torch.bfloat16, device="cuda").clamp_(-4, 4)
    x[:, ::16] = 1
    x[::16, :] = 1
    x[0, 0] = 5
    neighbor = torch.full_like(x, 48)
    stats = {}
    for mode in (False, True):
        a, at = paired(x, "activation", plan.cfg, plan.lib, pow2=mode)
        wide = torch.cat([x, neighbor])  # [M,K | 256,2560 | bf16 | 行主序]
        b, bt = paired(wide, "activation", plan.cfg, plan.lib, pow2=mode)
        delta = (decode(a) != decode(b)[:128]).sum().item()
        delta_t = (decode(at) != decode(bt)[:, :128]).sum().item()
        assert (delta == 0) == mode and (delta_t == 0) == mode, "相邻行的峰值影响不合预期"
        if mode:
            assert a[2].item() == 2**-9 and b[2].item() == 2**-5, "全局增益必须上取整"
        stats["pow2" if mode else "peak"] = dict(gains=[a[2].item(), b[2].item()], changed=delta, transposed=delta_t)
    x[16, :16] = 2**-13
    small = decode(paired(x, "activation", plan.cfg, plan.lib, pow2=True)[0])
    tiny = torch.cat([x, neighbor])  # [M,K | 256,2560 | bf16 | 行主序]
    large = decode(paired(tiny, "activation", plan.cfg, plan.lib, pow2=True)[0])
    stats["underflow"] = (small != large[:128]).sum().item()
    assert stats["underflow"] == 16, "极小块应触发已知例外"
    zero = paired(torch.zeros_like(x), "activation", plan.cfg, plan.lib, pow2=True)[0]
    assert zero[2].item() == 2**-126 and not decode(zero).any().item(), "全零增益错误"
    return stats


@torch.no_grad()
def check_replay(w: dict, trainer: Projections) -> None:
    """背景：采样图与权重打包图相互独立，不能替换输出地址。
    前因：仅比较当前字节可能漏掉解码图捕获的旧地址。
    过程：捕获单个解码投影，原位清零真实权重的显存副本再恢复，分别刷新后重放。
    后果：重放应得到原值、全零和相同原值，源文件保持只读。
    """
    plan = replace(trainer, training=False)
    name = "layers.0.linear_attn.in_proj_qkv.weight"
    original = w[name].clone()
    x = torch.randn((64, 1, 2560), dtype=torch.bfloat16, device="cuda")
    refresh(plan, w)
    verify_refresh(plan, w)
    expected = linear(x, w, name, plan)
    assert expected.any().item(), "原始投影必须非零"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        actual = linear(x, w, name, plan)
    graph.replay()
    assert torch.equal(expected, actual), "解码录图初值不一致"
    w[name].zero_()
    refresh(plan, w)
    graph.replay()
    assert not actual.any().item(), "解码图仍读取旧权重"
    w[name].copy_(original)
    refresh(plan, w)
    graph.replay()
    assert torch.equal(expected, actual), "恢复投影未复现"
    verify_refresh(plan, w)
    graph.reset()
    plan.refresh.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 2 << 30)
    torch.manual_seed(2026)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = create_projections("rn", "cute", True)
    folder = plan.engine.directory
    print(folder, flush=True)
    _, full = load_text(args.model_dir, torch.device("cuda", 0))
    w, wire = partition(full, 0)
    del full
    results, covered = {}, set()
    for name in keys(w):
        n, k = w[name].shape
        if (n, k) in covered:
            continue
        covered.add((n, k))
        x = torch.randn((257, k), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn((257, n), device="cuda", dtype=torch.bfloat16)
        for mode in ("rn", "block", "sr", "rht"):
            plan.cfg = model_ladder(DENSE)[MODES[mode]]
            stats = check(x, w[name].detach().requires_grad_(), dy, plan)
            results[f"{name}-{mode}"] = stats
        print(name, n, k, flush=True)
    assert len(covered) == 6 and len(results) == 24, "缺少真实投影形状"
    check_replay(w, plan)
    (folder / "checks.json").write_text(json.dumps(dict(cases=results, replay=True, scale=check_scale(plan)), indent=2, allow_nan=False))
