"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：采样温度、旧策略与优势符号共同决定每个词的梯度。
前因：正向概率正确仍可能漏乘1/T，或在负优势一侧错误停止梯度。
过程：用独立的全词表目标做FP64五点差分，再执行四个CPU分片的真实策略头。
后果：同时核验逐词权重、跨分片目标、尾块、分母和两路矩阵梯度，全程不启动CUDA。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

import torch
import torch.distributed as dist
from ablation import TP, v0, v9
from b300_checkpoint import Checkpoints
import b300_grpo_head as fast
from b300_grpo_head import policy_metrics, policy_weight, ppo_terms
from b300_optim import WireAdam
from countdown_options import arguments, validate
from grpo_log import training_options

with patch.dict(sys.modules, {k: Mock() for k in ("causal_conv1d", "fla.modules.fused_norm_gate", "fla.ops.gated_delta_rule")}):
    import b300_train as train

SHARD, CHUNK, TOTAL = 16, 4, 23
LABEL = torch.tensor([0, 15, 16, 31, 32, 47, 48, 63, 1])  # [E | 9 | int64 | 四片首尾与尾块]
ROWS = torch.arange(len(LABEL))
ADV = torch.tensor([1.0, -1.0, 0.8, -0.7, 1.3, -1.2, 0.4, -0.5, 0.0], dtype=torch.float64)
RATIO = torch.tensor([1.5, 0.8, 0.55, 1.8, 1.2, 0.98, 1.1, 0.92, 1.7], dtype=torch.float64)
TIS = torch.tensor([3.0, 0.2, 0.3, 3.5, 1.35, 0.8, 1.7, 0.9, 1.0], dtype=torch.float64)


@dataclass(frozen=True)
class Case:
    """背景：差分会扰动当前分数。前因：重新估计旧策略或TIS会把常量误当成变量。
    过程：保存未扰动的采样、旧策略和校正系数。后果：所有差分点使用同一份固定输入。
    """
    temperature: float
    tis: bool
    low: float
    high: float
    rollout: torch.Tensor
    old: torch.Tensor | None
    correction: torch.Tensor


def scenario(scores: torch.Tensor, temperature: float, tis: bool, ppo: bool, frozen: bool) -> Case:
    """背景：第0和1行应截断，第2和3行越过相反一侧仍需梯度。
    前因：只在同分布上测试时所有比值都为1。过程：分别反推旧策略和采样的对数概率。
    后果：有独立旧策略时，未截断行也覆盖TIS的0.5和2两端。
    """
    base = (scores / temperature).log_softmax(-1)[ROWS, LABEL]  # [E | 9 | fp64 | 未扰动目标概率对数]
    old = base - RATIO.log() if frozen else None
    rollout = base - (RATIO if ppo else TIS).log()
    if old is not None:
        rollout = old - TIS.log()
    correction = TIS.clamp(0.5, 2.0) if tis and (not ppo or frozen) else torch.ones_like(ADV)
    return Case(temperature, tis, 0.15 if ppo else 0.0, 0.25 if ppo else 0.0, rollout, old, correction)


def objective(scores: torch.Tensor, case: Case) -> torch.Tensor:
    """背景：PPO取两项收益的较小值。前因：复用生产掩码会让同一符号错误同时出现在两边。
    过程：全词表直接取对数概率，独立比较裁剪与未裁剪的有符号收益。
    后果：返回每个扰动的标量损失，9行共用模拟整批23词的分母。
    """
    logp = (scores / case.temperature).log_softmax(-1)[..., ROWS, LABEL]  # [N,E | 576,9 | fp64 | 每次扰动一行]
    gain = logp * ADV
    if case.low:
        ratio = (logp - (case.rollout if case.old is None else case.old)).exp()
        gain = torch.minimum(ADV * ratio, ADV * ratio.clamp(1 - case.low, 1 + case.high))
    return -(case.correction * gain).sum(-1) / TOTAL


def check_gradient(scores: torch.Tensor, case: Case) -> tuple[float, torch.Tensor]:
    """背景：9行各64个原始分数都需校验。前因：两点差分在过小步长下有相消误差。
    过程：用正负一倍及两倍步长消除二阶误差，再对照生产权重与整批诊断。
    后果：任一坐标误差达到1e-10或截断方向错误都会失败。
    """
    h = 1e-3
    delta = torch.eye(scores.numel(), dtype=torch.float64).unflatten(1, scores.shape)  # [N,E,V | 576,9,64 | fp64 | 逐坐标]
    plus, minus = objective(scores + h * delta, case), objective(scores - h * delta, case)
    plus2, minus2 = objective(scores + 2 * h * delta, case), objective(scores - 2 * h * delta, case)
    diff = (8 * (plus - minus) - (plus2 - minus2)) / (12 * h)
    numerical = diff.unflatten(0, scores.shape)  # [E,V | 9,64 | fp64 | 还原行与词号]
    loss = objective(scores, case)
    scaled = scores / case.temperature
    logpi = scaled[ROWS, LABEL] - torch.logsumexp(scaled, 1)
    weight = policy_weight(logpi, case.rollout, ADV, TOTAL, case.tis, case.temperature, case.old, case.low, case.high)
    probs = scaled.softmax(-1)
    probs[ROWS, LABEL] -= 1
    actual = weight[:, None] * probs  # [E,V | 9,64 | fp64 | 原始分数梯度]
    err = (actual - numerical).abs().max().item()
    assert err < 1e-10, f"FP64逐坐标差分误差过大{err}"
    stats = policy_metrics(logpi, case.rollout, ADV, case.tis, case.old, case.low, case.high)
    assert abs(stats["loss"] - loss.item() * TOTAL / len(ADV)) < 1e-14, "记录的策略损失和独立目标不同"
    if case.low:
        assert stats["ppo_clipped"] == 2 and stats["ppo_active"] == 6, "截断或零优势统计错误"
        assert weight.nonzero().squeeze(1).tolist() == list(range(2, 8)), "PPO截断方向错误"
    else:
        assert set(stats) == {"loss", "outside"}, "原路径出现PPO诊断"
    return err, numerical


def cpu_mm(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype, out: torch.Tensor | None = None) -> torch.Tensor:
    """背景：CPU没有BF16输入指定FP32输出的矩阵乘。前因：先输出BF16会额外舍入。
    过程：先无损扩为FP32再乘。后果：保留原矩阵输入的量化和输出精度。
    """
    assert a.device.type == b.device.type == "cpu" and out_dtype == torch.float32, "只允许CPU的FP32累加"
    return torch.matmul(a.float(), b.float(), out=out)


def cpu_addmm(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype, out: torch.Tensor) -> torch.Tensor:
    """背景：每块累加到同一FP32词表梯度。前因：CPU缺少对应的混合精度接口。
    过程：显式累加FP32矩阵乘。后果：尾块仍参与输出头梯度。
    """
    assert acc is out and out_dtype == torch.float32, "输出头梯度应原位累加"
    return out.add_(a.float() @ b.float())


def cpu_launchers(temperature: float) -> SimpleNamespace:
    """背景：CPU无法执行PTX。前因：只测普通头无法发现融合入口参数错序或重复缩放。
    过程：分别提供仅有旧入口或仅有温度入口的CPU实现，以张量代替设备指针。
    后果：可验证Python调用与跨片合并，机器指令仍需独立检查。
    """
    def stats(scores: torch.Tensor, ids: torch.Tensor, rows: int, shard: int, maximum: torch.Tensor,
              denom: torch.Tensor, chosen: torch.Tensor, inv: float, stream: int) -> int:
        """背景：每片只持有部分目标词。前因：分片间必须在调温后统一基准。
        过程：检查参数并返回三项局部统计。后果：未持有目标的分片贡献0。
        """
        assert inv == 1 / temperature and stream == 7 and scores.shape == (rows, shard), "统计核参数不符"
        scaled = scores * inv  # [C,V/4 | 4,16 | fp32 | 本地分数]
        maximum.copy_(scaled.amax(1))
        denom.copy_((scaled - maximum[:, None]).exp().sum(1))
        local = scaled[torch.arange(rows), ids.clamp(0, shard - 1)]  # [C | 4 | fp32 | 本地目标]
        chosen.copy_(local * ((ids >= 0) & (ids < shard)))
        return 0

    def grad(scores: torch.Tensor, ids: torch.Tensor, maximum: torch.Tensor, reciprocal: torch.Tensor,
             weight: torch.Tensor, rows: int, shard: int, out: torch.Tensor, inv: float, stream: int) -> int:
        """背景：全局最大值已经调温。前因：再次缩放会影响整行梯度。
        过程：按全局分母计算本地概率并减独热值。后果：按实际接口写回BF16梯度。
        """
        assert inv == 1 / temperature and stream == 7 and out.shape == (rows, shard), "梯度核参数不符"
        probs = (scores * inv - maximum[:, None]).exp() * reciprocal[:, None]
        target = (ids[:, None] == torch.arange(shard)).float()  # [C,V/4 | 4,16 | fp32 | 本地独热值]
        out.copy_((probs - target) * weight[:, None])
        return 0

    if temperature == 1.0:
        return SimpleNamespace(launch_grpo_stats=lambda s, i, n, v, m, d, y, t: stats(s, i, n, v, m, d, y, 1.0, t),
                               launch_grpo_grad=lambda s, i, m, d, w, n, v, g, t: grad(s, i, m, d, w, n, v, g, 1.0, t))
    stats.argtypes = None
    return SimpleNamespace(launch_grpo_stats_temp=stats, launch_grpo_grad_temp=grad)


def check_head(x: torch.Tensor, head: torch.Tensor, case: Case, reference: torch.Tensor) -> float:
    """背景：4个分片各16列，块长4，最后1行。前因：单片检查无法发现目标归属与全局分母错误。
    过程：用四线程同步求和与最大值，替换设备检查和矩阵乘接口，执行原分块策略头。
    后果：逐片核对对数概率、隐藏梯度和本地输出头梯度，参考仅在矩阵乘前舍入一次BF16。
    """
    fence = Barrier(TP, timeout=10)
    shards = [torch.empty(0)] * TP
    lib = cpu_launchers(case.temperature)

    def gather(output: torch.Tensor, pack: torch.Tensor, group: dist.ProcessGroup) -> None:
        """背景：融合头收集四份三行统计。前因：各片最大值一般不同。
        过程：固定卡序复制四份数据。后果：生产代码负责恢复全局概率。
        """
        shards[group.rank()] = pack
        fence.wait()
        torch.stack(shards, out=output)
        fence.wait()

    def reduce(value: torch.Tensor, group: dist.ProcessGroup, op: dist.ReduceOp = dist.ReduceOp.SUM) -> None:
        """背景：四线程的输入会原位覆盖。前因：过早写回可能污染其他线程的读数。
        过程：先等待全部输入，再等待各自完成拷贝。后果：每个分片都用同一组未归约数据。
        """
        shards[group.rank()] = value
        fence.wait()
        parts = torch.stack(shards)
        fence.wait()
        assert op in (dist.ReduceOp.MAX, dist.ReduceOp.SUM), "策略头出现未覆盖的归约"
        value.copy_(parts.amax(0) if op == dist.ReduceOp.MAX else parts.sum(0))

    @torch.no_grad()
    def run(rank: int, fused: bool) -> tuple:
        """背景：每片的词号从0起算。前因：本地词表不能表示全部目标。
        过程：传递全局标签和本地连续行。后果：原策略头负责跨片归约和独热扣除。
        """
        group = Mock()
        group.rank.return_value, group.size.return_value = rank, TP
        local = head[rank * SHARD:(rank + 1) * SHARD]  # [V/4,H | 16,8 | bf16 | 词表行连续]
        old = None if case.old is None else case.old.float()
        if fused:
            return fast.policy_head_fast(x, local, LABEL, case.rollout.float(), ADV.float(), group, v9 if case.tis else v0,
                                         lib, TOTAL, case.temperature, old, case.low, case.high)
        return train.policy_head(x, local, LABEL, case.rollout.float(), ADV.float(), group, v9 if case.tis else v0,
                                 TOTAL, case.temperature, old, case.low, case.high)

    logits = x.double() @ head.double().T  # [E,V | 9,64 | fp64 | 全词表]
    expected = (logits / case.temperature).log_softmax(-1)[ROWS, LABEL]
    grad = reference.bfloat16().float()
    dx, dw = grad @ head.float(), grad.T @ x.float()
    with patch.multiple(train, SHARD=SHARD, VOCAB=SHARD * TP, CHUNK=CHUNK), patch.object(torch.Tensor, "is_cuda", True), \
            patch.object(torch, "mm", cpu_mm), patch.object(torch, "addmm", cpu_addmm), \
            patch.object(dist, "all_reduce", reduce), ThreadPoolExecutor(max_workers=TP) as pool:
        result = list(pool.map(run, range(TP), [False] * TP))
        with patch.multiple(fast, SHARD=SHARD, CHUNK=CHUNK), patch.object(dist, "all_gather_single", gather), \
                patch.object(torch.Tensor, "data_ptr", lambda tensor: tensor), \
                patch.object(torch.cuda, "current_stream", return_value=Mock(cuda_stream=7)):
            result.extend(pool.map(run, range(TP), [True] * TP))
    if case.temperature != 1.0:
        for entry in (lib.launch_grpo_stats_temp, lib.launch_grpo_grad_temp):
            assert entry.argtypes[-2:] == [ct.c_float, ct.c_void_p], "温度倒数须在流地址之前"
    error = 0.0
    for rank, (logpi, actual_dx, actual_dw) in enumerate(result):
        error = max(error, (logpi.double() - expected).abs().max().item())
        assert torch.allclose(actual_dx, dx, rtol=0, atol=1e-7), "全组隐藏梯度与差分参考不符"
        assert torch.allclose(actual_dw, dw.chunk(TP)[rank % TP], rtol=0, atol=1e-7), "词表分片梯度与差分参考不符"
    assert error < 1e-6, f"策略头对数概率误差过大{error}"
    return error


def check_microbatches() -> None:
    """背景：两段微批分别有32和64个有效词。前因：旧策略可能带填充，也可能已经去掉填充。
    过程：记录两个策略头的实参，分别构造全截断与部分截断的输出，核验分母与更新次数。
    后果：两条训练路径都必须忽略填充值，全截断时清理提前反传的微批梯度并保留步号。
    """
    prompt = torch.ones((64, 256), dtype=torch.long)
    words = torch.ones((64, 2), dtype=torch.long)
    lengths = torch.tensor([1] * 32 + [2] * 32)
    adv = torch.tensor([1.] * 32 + [-1.] * 32)
    valid = torch.arange(2)[None, :] < lengths[:, None]
    old = torch.full((64, 2), float("nan"))  # [B,S | 64,2 | fp32 | 填充位置不可读取]
    old[valid] = torch.linspace(-4, -2, 96)
    rollout = old - 1.0
    weights = {"lm_head.weight": torch.ones(1)}
    mesh = train.Mesh(None, [], {}, training=True)

    def apply(w: dict, group: object, opt: WireAdam, dw: torch.Tensor, pair: object, trace: bool, clip: float) -> tuple:
        """背景：整批只更新一次。前因：CPU测试不运行设备优化器。
        过程：用实际调用次数推进步号。后果：全截断仍更新时可检出。
        """
        opt.step += 1
        return 1., None

    for fused in (False, True):
        mesh.head_lib = Mock() if fused else None
        target = "policy_head_fast" if fused else "policy_head"
        for active in (False, True):
            opt = Mock(spec=WireAdam, step=3)
            frozen = old if active else old[valid]  # [E | 96 | fp32 | 去填充时保持词序]
            selected = old[valid]  # [E | 96 | fp32 | 整批旧策略]
            selected[:32] += 0.0 if active else 0.7
            selected[32:] -= 0.7
            parts = [(pi, torch.zeros(len(pi), 1), torch.zeros(1)) for pi in (selected[:32], selected[32:])]
            weights["lm_head.weight"].grad = torch.zeros(1)
            with patch.object(train, "forward", return_value=torch.zeros(32, 2, 1)), patch.object(train, "_micro_backward"), \
                    patch.object(train, target, side_effect=parts) as head, patch.object(train, "apply_tp", apply):
                row = train.train_tp(weights, {}, None, opt, prompt, words, rollout, lengths, adv, mesh, tis=True,
                                     temperature=0.9, old_logpi=frozen, ppo_clip_low=0.15, ppo_clip_high=0.25)
            assert head.call_count == 2 and row["active"] == 96, "分块方式或全局分母错误"
            for call, span in zip(head.call_args_list, (slice(0, 32), slice(32, 96)), strict=True):
                total, temperature, previous, low, high = call.args[-5:]
                assert (total, temperature, low, high) == (96, 0.9, 0.15, 0.25), "训练参数未传至策略头"
                assert torch.equal(previous, old[valid][span]) and torch.equal(call.args[3], rollout[valid][span]), "微批错位"
            assert row["updated"] == active and row["optimizer_step"] == 3 + int(active), "截断后步号错误"
            assert row["ppo_clipped"] == (64 if active else 96) and row["ppo_active"] == 32 * active, "整批掩码计数错误"
            assert active or weights["lm_head.weight"].grad is None, "全截断时残留微批梯度"
    print("M0 both train_tp paths, masked/packed old_logpi and fully clipped skip OK")


def check_options() -> None:
    """背景：原长程训练只调低采样温度。前因：默认开启匹配或裁剪会改变旧曲线。
    过程：核验原命令、新开关、无效范围和恰好等于两侧边界的概率比。
    后果：未开启时无额外账本字段，等号与正负优势反侧均有梯度。
    """
    parser = argparse.ArgumentParser()
    arguments(parser, 1e-6)
    args = parser.parse_args(["--temperature", "0.9"])
    validate(args)
    assert not args.match_temperature and args.ppo_clip_low == args.ppo_clip_high == 0, "原命令默认行为改变"
    assert "match_temperature" not in training_options(args), "V8.1不应新增字段"
    flags = Checkpoints(args).request(1, "after", None)["flags"]
    assert not {"match_temperature", "ppo_clip_low", "ppo_clip_high"}.intersection(flags), "旧检查点参数集合改变"
    args = parser.parse_args(["--match-temperature", "--temperature", "0.7", "--ppo-clip-low", ".15", "--ppo-clip-high", ".25"])
    validate(args)
    assert args.match_temperature and training_options(args)["ppo_clip_high"] == 0.25, "策略开关未记录"
    assert Checkpoints(args).request(1, "after", None)["flags"]["ppo_clip_low"] == 0.15, "新检查点缺少策略参数"
    for flag, bad in (("--temperature", "0"), ("--ppo-clip-low", "-1"), ("--ppo-clip-high", "nan")):
        try:
            validate(parser.parse_args([flag, bad]))
        except AssertionError:
            continue
        raise AssertionError(f"{flag}未拒绝非法取值")
    ratio = torch.tensor([1.25, 0.75], dtype=torch.float64)
    adv = ADV[:2]  # [E | 2 | fp64 | 一正一负]
    actual, _, clipped = ppo_terms(ratio.log(), torch.zeros_like(adv), adv, False, None, 0.25, 0.25)
    assert torch.equal(ratio, actual) and not clipped.any(), "边界等号不应截断"
    zero = torch.zeros(2)
    masked = policy_weight(zero, zero - 1000, torch.tensor([1., 0.]), 2, True, 0.9, None, 0.2, 0.2)
    assert torch.equal(masked, zero), "已截断或零优势词不应因概率比溢出产生非数"
    print("M0 defaults, CLI validation and inclusive PPO boundaries OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("数值核验需要启用断言")
    torch.set_num_threads(1)
    check_options()
    check_microbatches()
    rng = torch.Generator().manual_seed(2027)
    x = torch.randint(-8, 9, (len(ADV), 8), generator=rng).bfloat16() / 8  # [E,H | 9,8 | bf16 | 紧凑行]
    head = torch.randint(-8, 9, (TP * SHARD, 8), generator=rng).bfloat16() / 8  # [V,H | 64,8 | bf16 | 词表连续]
    scores = x.double() @ head.double().T
    modes = [(tis, ppo, frozen) for tis in (False, True) for ppo in (False, True) for frozen in (False, True) if ppo or not frozen]
    for temperature in (0.9, 1.0, 0.7):
        peak, log_error = 0.0, 0.0
        for tis, ppo, frozen in modes:
            case = scenario(scores, temperature, tis, ppo, frozen)
            error, grad = check_gradient(scores, case)
            peak = max(peak, error)
            log_error = max(log_error, check_head(x, head, case, grad))
        print(f"T={temperature} cases={len(modes)} FP64 max_abs_err={peak:.3e} TP4 logpi_max_abs={log_error:.3e} dx/dw OK")
    assert not torch.cuda.is_initialized(), "CPU核验不能初始化CUDA"
    print("M0 CPU PASS (Python head and simulated fused dispatch)")
