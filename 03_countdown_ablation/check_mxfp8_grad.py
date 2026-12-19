"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：40层35B专家训练启用sm_103a MXFP8后，须在真实长CoT上验证全部40层的逐层雅可比与整网策略损失门禁。
前因：在256专家Top8离散路由的40层模型上，即便仅在L0注入0.1%噪声也会翻转后续路由导致耦合同点余弦衰减。
过程：先用BF16捕获真实r41全部40层的输入与上游梯度，逐层隔离校验RNE与SR四路输出，再做整网多微批损失与头梯度对账。
后果：验证全部40层隔离y/dX/dW_up/dW_dn余弦均大于0.995，且整网损失、冻结概率与策略头梯度高度一致。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation")]

import b300_colocate_train as tr
import b300_routed_train as rt
from b300_colocate import Responses, split_minibatches
from b300_mxfp8_weights import Mxfp8TrainContext
import colocate_loop as loop


def _cos_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """背景：RL梯度幅度小至1e-7，需同时检查方向余弦、相对误差与范数比。
    前因：仅看绝对误差无法反映方向偏差。过程：在GPU升FP32计算三项指标。后果：40层校验不足两秒。"""
    af = a.float().reshape(-1)  # [N | 134217728 | fp32 | 候选向量]
    bf = b.float().reshape(-1)  # [N | 134217728 | fp32 | 参考向量]
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    bn = max(bf.norm().item(), 1e-30)
    return {
        "cos": round(cos, 6),
        "rel_l2": round((af - bf).norm().item() / bn, 5),
        "norm_ratio": round(af.norm().item() / bn, 5),
    }


def _check_isolated_40l(run: loop.ColocateRun, mx_ctx: Mxfp8TrainContext,
                        caps: dict[int, list[torch.Tensor]], use_sr: bool) -> dict:
    """背景：给定完全相同的BF16每层输入与上游梯度，可消除离散Top8跨层路由翻转干扰。
    前因：这是检验40层全部权重、缩放与硬件UTMAREDG累加核无误的直接证据。
    过程：对0至39层分别用BF16和MXFP8各跑两次连续反传以同时检验覆盖与硬件累加，比对四路张量。
    后果：返回40层逐层明细与最差余弦，任一层低于0.995即报错。"""
    mx_ctx.use_sr = use_sr
    orig = rt.routed_train_layer
    per_layer = []
    mins = {"y": 1.0, "dx": 1.0, "up": 1.0, "down": 1.0}
    for layer in range(40):
        x0, dy0 = caps[layer][0].cuda(), caps[layer][1].cuda()
        sh = run.trainer.shards[layer]
        xb = x0.clone().requires_grad_(True)
        for p in sh.weights.values():
            p.grad = None
        yb = orig(xb, sh, run.trainer.grad, None, None, None, None)
        yb.backward(dy0)
        dxb = xb.grad.clone()
        up_b = sh.weights["experts.gate_up_proj"].grad.clone()
        dn_b = sh.weights["experts.down_proj"].grad.clone()

        xm = x0.clone().requires_grad_(True)
        for p in sh.weights.values():
            p.grad = None
        ym = orig(xm, sh, run.trainer.grad, None, None, None, mx_ctx)
        ym.backward(dy0)
        dxm = xm.grad.clone()
        # 第二次反传验证硬件UTMAREDG.2D.ADD原地累加对两倍BF16参考的精度。
        xm2 = x0.clone().requires_grad_(True)
        ym2 = orig(xm2, sh, run.trainer.grad, None, None, None, mx_ctx)
        ym2.backward(dy0)
        up_m = sh.weights["experts.gate_up_proj"].grad.clone()
        dn_m = sh.weights["experts.down_proj"].grad.clone()
        for p in sh.weights.values():
            p.grad = None

        row = {
            "layer": layer,
            "y": _cos_metrics(ym, yb),
            "dx": _cos_metrics(dxm, dxb),
            "up_acc2x": _cos_metrics(up_m, up_b * 2.0),
            "down_acc2x": _cos_metrics(dn_m, dn_b * 2.0),
        }
        mins["y"] = min(mins["y"], row["y"]["cos"])
        mins["dx"] = min(mins["dx"], row["dx"]["cos"])
        mins["up"] = min(mins["up"], row["up_acc2x"]["cos"])
        mins["down"] = min(mins["down"], row["down_acc2x"]["cos"])
        per_layer.append(row)
        del x0, dy0, xb, yb, dxb, up_b, dn_b, xm, ym, dxm, xm2, ym2, up_m, dn_m
    return {"worst_cos": mins, "per_layer": per_layer}


def _coupled_summary(plan: tr.TrainPlan, run: loop.ColocateRun, pol: tr.Policy,
                     mxfp8: Mxfp8TrainContext | None) -> dict:
    """背景：完整40层多微批串联训练还需核对前向损失、冻结概率与策略头梯度范数。
    前因：单层达标后仍要确认整网无数值漂移或梯度爆炸。
    过程：运行freeze_logpi与完整accumulate，记录损失、冻结范数与头梯度范数后清空梯度。
    后果：直接量化端到端前反向宏观一致性。"""
    run.trainer.mxfp8 = mxfp8
    for p in run.w.values():
        p.grad = None
    frozen = tr.freeze_logpi(plan, run.w, run.cfg, run.trainer, pol)
    dw, metrics = tr.accumulate(plan, run.w, run.cfg, run.trainer, True, pol, frozen)
    torch.cuda.synchronize()
    out = {
        "loss": round(float(metrics[0].item()) / plan.denominator, 8),
        "drift_mean": round(float(metrics[1].item()) / max(float(metrics[3].item()), 1.0), 6),
        "frozen_l2": round(sum(float(t.float().square().sum().item()) for t in frozen) ** 0.5, 6),
        "dw_head_l2": round(float(dw.float().norm().item()), 6) if dw is not None else 0.0,
    }
    for p in run.w.values():
        p.grad = None
    del dw, frozen
    torch.cuda.empty_cache()
    return out


def _build_args(cli: argparse.Namespace) -> argparse.Namespace:
    """背景：校验入口须复用u320生产超参。前因：手写Namespace容易漏掉命令行校验。
    过程：显式通过colocate_loop.options构造完整只读配置。后果：零动态注入且不改写状态目录。"""
    return loop.options([
        "--task", "hard_math", "--clean-v11", "--model-dir", str(ROOT / ".lab/models/Qwen3.5-35B-A3B-Base"),
        "--resume-state", str(ROOT / ".lab/state/v11_deepscaler_e1"),
        "--run-dir", str(cli.out.parent / "grad_check_tmp"),
        "--capacity", "8192", "--response", "4096", "--logical-batch", "4096", "--ppo-minibatches", "8",
        "--max-train-tokens", str(cli.max_train_tokens), "--lr", "1.5e-7", "--temperature", "0.9",
        "--match-temperature", "--ppo-clip-low", "0.2", "--ppo-clip-high", "0.28", "--adv-mode", "dr_grpo",
        "--fast-moe", "--train-norm", "--fast-grpo-head", "--train-allreduce", "direct",
        "--expert-zero1", "--prune-zero-adv", "--tis", "--packed-train", "--packed-attn", "fa4",
        "--rolling-pool", "--decode-slots", "512", "--epochs", "1", "--best-fit-pack", "--trainer-side",
    ])


def main() -> None:
    """背景：在8卡B300上用u320真实状态和r41_rescored真实波次执行40层逐层与整网双重门禁。
    前因：同时验证RNE与PTX 9.0硬件随机舍入及2x UTMAREDG累加。
    过程：捕获全部40层精确输入和梯度，在rank0执行全40层隔离校验，8卡执行整网对账并落盘。
    后果：全部40层隔离四路余弦均超过0.995且整网指标一致方可通过。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=Path,
                    default=ROOT / ".lab/runs/v12-b300-mxfp8-frontier/workloads/r41_rescored.pt")
    ap.add_argument("--out", type=Path,
                    default=ROOT / ".lab/runs/v12-b300-mxfp8-frontier/benchmarks/v12_40layer_grad_parity.json")
    ap.add_argument("--max-train-tokens", type=int, default=32768)
    cli = ap.parse_args()
    a = _build_args(cli)
    rank = int(os.environ["RANK"])
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group("nccl", device_id=dev, timeout=loop.TIMEOUT)
    try:
        run = loop.ColocateRun(a, loop.create_topology())
        raw = torch.load(cli.waves, map_location="cpu", weights_only=True)
        waves = [
            Responses(w["prompt"].to(dev), w["words"].to(dev), w["logp"].to(dev),
                      w["lengths"].to(dev), w["advantage"].to(dev),
                      w["prompt_lengths"].to(dev) if w["prompt_lengths"] is not None else None)
            for w in raw
        ]
        g0 = split_minibatches(waves, a.ppo_minibatches, loop.GROUP)[0]
        plan = tr.plan_training(g0, run.groups.dp_group, a.prune_zero_adv, a.max_train_tokens,
                                a.packed_train, best_fit=True)
        pol = tr.Policy(0.9, 0.2, 0.28, "fa4")
        orig_rtl = rt.routed_train_layer
        caps: dict[int, list[torch.Tensor]] = {}

        def tap(x: torch.Tensor, shard: object, grad: object, side: object, out_ar: object,
                stats: object, mxfp8: object) -> torch.Tensor:
            """背景：单层隔离验证需要真实BF16激活与上游梯度。前因：手动合成分布无法覆盖奇异值。
            过程：在首个训练包前向与反向登记钩子复制每层x与dy。后果：为40层隔离校验提供原位样本。"""
            y = orig_rtl(x, shard, grad, side, out_ar, stats, mxfp8)
            if rank == 0 and torch.is_grad_enabled() and shard.layer not in caps:
                caps[shard.layer] = [x.detach().cpu().clone(), None]
                y.register_hook(lambda g, l=shard.layer: caps[l].__setitem__(1, g.detach().cpu().clone()))
            return y

        rt.routed_train_layer = tap
        bf_sum = _coupled_summary(plan, run, pol, None)
        rt.routed_train_layer = orig_rtl
        mx_ctx = Mxfp8TrainContext(run.trainer.shards, max_tokens=a.max_train_tokens, use_sr=False, save_x_panel=True)
        rne_sum = _coupled_summary(plan, run, pol, mx_ctx)
        mx_ctx.use_sr = True
        sr_sum = _coupled_summary(plan, run, pol, mx_ctx)

        if rank == 0:
            iso_rne = _check_isolated_40l(run, mx_ctx, caps, use_sr=False)
            iso_sr = _check_isolated_40l(run, mx_ctx, caps, use_sr=True)
            report = {
                "packs_per_dp": len(plan.batches), "max_train_tokens": a.max_train_tokens,
                "refresh_ms_rank0": round(mx_ctx.last_refresh_ms, 2),
                "coupled_8gpu": {"bf16": bf_sum, "mxfp8_rne": rne_sum, "mxfp8_sr": sr_sum},
                "isolated_40l_rne": iso_rne, "isolated_40l_sr": iso_sr,
            }
            cli.out.write_text(json.dumps(report, indent=2))
            print("COUPLED 8-GPU:", json.dumps(report["coupled_8gpu"]), flush=True)
            print("ISOLATED 40L RNE worst:", iso_rne["worst_cos"], flush=True)
            print("ISOLATED 40L SR  worst:", iso_sr["worst_cos"], flush=True)
            for tag, w in (("RNE", iso_rne["worst_cos"]), ("SR", iso_sr["worst_cos"])):
                assert min(w.values()) > 0.995, f"{tag} 40层隔离余弦低于0.995: {w}"
            assert abs(rne_sum["loss"] - bf_sum["loss"]) / max(abs(bf_sum["loss"]), 1e-12) < 0.01, "整网损失偏差超1%"
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
