"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：八个逻辑进程必须按相同顺序交换原始梯度和已更新权重。
前因：单卡模拟公式无法检出归约方向、组内编号、融合桶地址或空副本错误。
过程：用PyTorch线程进程组运行实际调度和融合表，设备分配和两个设备核替换为CPU操作。
后果：无需本机网络、显存或大张量即可与完整FP32模型核对每个更新输入。
"""

from concurrent.futures import ThreadPoolExecutor, wait
import ctypes as ct
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from torch.testing._internal.distributed import multi_threaded_pg as threaded

import b300_colocate as m1
import b300_optim as optim
from b300_colocate_train import plan_training, train_colocated
from b300_tp import KV, PER_HEAD, REPLICATED, Weights
from colocate_loop import gather_responses


def reduce_to_owner(group: dist.ProcessGroup, tensors: list[torch.Tensor], opts: object) -> object:
    """背景：线程后端只提供全收集与全归约。前因：专家需要指定组内接收端。
    过程：收集两端梯度和目标编号，检查方向一致后只向接收端写入总和。
    后果：发送端填入非有限值，任何误用都能在全局检查中发现。
    """
    x, = tensors
    data = torch.stack((x, torch.full_like(x, opts.rootRank)))
    parts = [torch.empty_like(data) for _ in range(group.size())]
    work = group.allgather([parts], [data])
    a, b = parts
    assert torch.equal(a[1], b[1]), "同号分片指定了不同的目标"
    if group.rank() == opts.rootRank:
        x.copy_(a[0] + b[0])
    else:
        x.fill_(float("nan"))
    return work


def dense_oracle(parts: list[Weights], factor: float) -> tuple[float, list[dict]]:
    """背景：每个缩小张量保留八个标量。前因：参考实现若复用重数函数会掩盖去重错误。
    过程：显式取头、门控和KV的独立副本，拼出完整模型的FP32梯度向量。
    后果：得到单卡范数和每个分片应见到的未裁剪梯度。
    """
    flat, oracle = [], []
    for lane, weights in enumerate(parts):
        values = {}
        for name in weights:
            if name == "norm.weight" or name.endswith(REPLICATED):
                value, unique = 1, lane == 0
            elif name.endswith(PER_HEAD + (".mlp.gate.weight",)):
                value, unique = 10, lane == 0
            elif name.endswith(KV):
                value, unique = (3 if lane < 2 else 7), lane % 2 == 0
            else:
                value, unique = lane + 1, True
            values[name] = value * factor
            if unique:
                flat.extend([values[name]] * 8)
        oracle.append(values)
    dense = torch.tensor(flat, dtype=torch.float32)
    return dense.norm().item(), oracle


def check_fractional_clip(groups: m1.Topology) -> float:
    """背景：微型融合表用二进制可精确表示的半幅裁剪，真实阈值可能产生任意比例。
    前因：只测半幅无法区分通用缩放与固定移位，异常值也可能只出现在一个分片。
    过程：独立构造15个FP32向量，分别复制1、2、4、8次，再单独向末卡注入非有限值。
    后果：所有更新输入与单卡结果一致，异常时八卡须一起拒绝更新。
    """
    world = groups.world_group
    rank = world.rank()
    dense = torch.sin(torch.arange(15 * 19, dtype=torch.float32) * .37) / 32
    reference = dense.norm().item()
    limit = .137
    index = [rank, 8 + rank % 4, 12 + rank % 4 // 2, 14]
    parts = list(dense.chunk(15))
    local = [(parts[i].clone(), n) for i, n in zip(index, (1, 2, 4, 8), strict=True)]
    norm = m1.global_clip(local, world, limit)
    assert abs(reference - norm) < 1e-6, "非整数梯度范数错误"
    errors = [(g - parts[i] * (limit / reference)).abs().max().item() for (g, _), i in zip(local, index, strict=True)]
    if rank == 7:
        local[0][0][0] = float("nan")
    try:
        m1.global_clip(local, world, 0.)
    except AssertionError as exc:
        assert "非有限" in str(exc), "错误的异常门禁"
    else:
        raise AssertionError("单卡非有限值未阻止全局更新")
    return max(errors)


def cpu_tables() -> SimpleNamespace:
    """背景：生产构表使用页锁定内存和设备缓冲。前因：CPU测试必须避免实际分配设备。
    过程：只替换存储目的地，行号、梯度桶、描述符、主权重和动量由生产代码创建。
    后果：可验证533和573两种表长与实际优化器状态数量。
    """
    return SimpleNamespace(empty=lambda shape, dtype=None, device=None, pin_memory=False: torch.empty(shape, dtype=dtype),
                           empty_like=lambda x, device: torch.empty_like(x), zeros_like=torch.zeros_like,
                           zeros=lambda n, device, dtype: torch.zeros(n, dtype=dtype),
                           from_numpy=lambda x: SimpleNamespace(cuda=lambda: torch.from_numpy(x)),
                           float32=torch.float32, int32=torch.int32, bfloat16=torch.bfloat16, int64=torch.int64,
                           cuda=SimpleNamespace(get_device_capability=lambda: (10, 3)))


def capture_head(opt: optim.WireAdam, tp: dist.ProcessGroup, kv: dist.ProcessGroup, dw: torch.Tensor, stream: int) -> None:
    """背景：空副本由优化器内部创建输出头零梯度。前因：CPU核不能从裸指针还原对象生存期。
    过程：记录实际传入的头梯度，再执行原打包及归约。后果：两侧的指针检查使用相同规则。
    """
    opt.lib.head = dw
    optim.pack_wire(opt, tp, kv, dw, stream)


class TinyWire:
    """实际参数名与精度不变，八元素短张量按原始顺序映射到同一连续字节区。"""

    def __init__(self, part: Weights, groups: m1.Topology, zero: bool) -> None:
        """背景：每个线程需要独立的动态库记录器。前因：主权重缺片或多分配不能由最终范数判定。
        过程：检查独立状态和全部可导叶子，把融合表的两个调用接到当前实例。
        后果：后续检查仍使用真实梯度指针和全量通信顺序。
        """
        self.wire = torch.zeros(sum(8 * t.element_size() for t in part.values()), dtype=torch.uint8)
        w, start = {}, 0
        for name in sorted(part, key=lambda k: (part[k].nbytes % 32, k)):
            end = start + 8 * part[name].element_size()
            w[name] = self.wire[start:end].view(part[name].dtype)  # [N | 8 | bf16或fp32 | 同址连续]
            start = end
        self.adam = m1.ColocateAdam(w, groups, 1., zero)
        self.opt = self.adam.opt
        expected = 533 if zero else 573
        o = self.opt
        assert len(o.params) == len(o.masters) == len(o.moments) == o.ids.numel() == expected, "优化器实际状态数量错误"
        assert all(p.requires_grad for p in w.values()), "未归属的专家也需要本地梯度"
        assert all(t.dtype == torch.float32 for pair in o.moments for t in pair), "动量必须是FP32"
        assert [k for k, p in o.params] == list(m1.owned_parameters(w, groups.dp_group.rank(), zero)), "构表顺序错误"
        assert all(p.data_ptr() != master.data_ptr() for (_, p), master in zip(o.params, o.masters, strict=True)), "主权重别名"
        o.lib.pack.side_effect = self.pack
        o.lib.update_wire.side_effect = self.update
        self.seen = {}

    def pack(self, addr: int, count: int, stream: int) -> int:
        """背景：实际打包核将归一化完整梯度除四，门控和头归一化直接写入。
        前因：梯度桶地址按归属后的新行号编码。
        过程：核验每个指针，按描述符平均位把梯度送入实际桶内偏移。
        后果：后续归约或裁剪若错误读取原梯度，会与参考向量不一致。
        """
        opt = self.opt
        assert addr == opt.table.data_ptr() and count == len(opt.params), "上传表的地址或长度错误"
        self.seen = {}
        for row, (key, p) in zip(opt.table.tolist(), opt.params, strict=True):
            g = opt.lib.head if key == optim.HEAD else p.grad
            assert row[0] == p.data_ptr() and row[4] == g.data_ptr(), f"{key}模型或梯度地址错误"
            if row[5]:
                bucket = opt.buckets[int(key.endswith(KV))]
                offset = (row[5] - bucket.data_ptr()) // 4
                g32 = bucket.narrow(0, offset, 8)
                g32.copy_(g.float() * (0.25 if row[7] >> 32 else 1.))
                g = g32
            self.seen[key] = g
        return 0

    def update(self, addr: int, ids: int, n: int, lr: float, step: int, stream: int) -> int:
        """背景：CPU不执行设备AdamW算术。前因：仅统计调用次数不能发现剪裁输入或写回归属错误。
        过程：检查参数号、步号并用已裁剪梯度作为可辨认的写回值。
        后果：广播后能逐字节检查两个副本以及每个非归属专家。
        """
        opt = self.opt
        assert addr == opt.table.data_ptr() and ids == opt.ids.data_ptr() and n == len(self.seen), "融合写回表不符"
        assert step == opt.step + 1 and lr == 0.25 and stream == 1, "步号或学习率错误"
        for key, p in opt.params:
            p.copy_(self.seen[key])
        return 0

    def check(self, scale: int, norm: float, oracle: dict, clip: bool) -> float:
        """背景：第一轮两侧都有梯度，第二轮仅零号副本有梯度。
        前因：空侧仍持有一半专家的状态，也必须更新并回传。
        过程：按分片编号产生可精确表示的局部梯度，检查全部更新输入和同步后的原始字节。
        后果：覆盖完整与半数专家状态、裁剪与关闭裁剪两种情况。
        """
        groups, w = self.adam.groups, self.adam.weights
        lane = groups.tp_group.rank()
        if scale:
            for k, p in w.items():
                value = 1 if k == "norm.weight" or k.endswith(REPLICATED) else lane + 1
                if k != optim.HEAD:
                    p.grad = torch.full_like(p, value * scale / 1024)
        head = torch.full((8,), (lane + 1) * scale / 1024)
        before = self.opt.step
        measured = self.adam.apply(head if scale else None, 0.25, norm / 2 if clip else 0.)
        assert self.opt.step == before + 1 and all(p.grad is None for p in w.values()), "未释放梯度或步号错误"
        for name, p in w.items():
            want = oracle[name] / (2 if clip else 1)
            assert (p.float() - want).abs().max().item() < 1e-6, f"{name}的梯度或广播错误"
            if name in self.seen:
                assert (self.seen[name].float() - want).abs().max().item() < 1e-6, f"{name}裁剪错误"
        gathered = gather_responses(self.wire[None, :], groups.dp_group)
        assert torch.equal(gathered[0], gathered[1]), "同步后分片字节不一致"
        return abs(norm - measured)


def worker(rank: int, store: dist.Store, parts: list[Weights], references: list) -> tuple[float, float]:
    """背景：八个线程分别拥有四个通信组。前因：单测需验证单侧空批的收发不会分叉。
    过程：用真实组创建代码，覆盖跳过、单侧空批和两侧更新，并核对每对卡的归属。
    后果：任一线程失败就唤醒其他线程并让测试失败。
    """
    try:
        dist.init_process_group("threaded", rank=rank, world_size=8, store=store, timeout=timedelta(seconds=30))
        groups = m1.create_topology()
        replica, lane = divmod(rank, 4)
        assert dist.get_process_group_ranks(groups.tp_group) == list(range(replica * 4, replica * 4 + 4)), "TP组错误"
        assert dist.get_process_group_ranks(groups.kv_pair) == [rank & ~1, rank | 1], "KV组错误"
        assert dist.get_process_group_ranks(groups.dp_group) == [lane, lane + 4], "DP组错误"
        tokens = torch.arange(24).unflatten(0, (8, 3))  # [B,T | 8,3 | int64 | 行主序]
        wave = m1.Responses(tokens, tokens, tokens.float(), torch.tensor([1, 2, 3, 1] * 2), torch.zeros(8))
        plan = plan_training([wave], groups.dp_group, True, 8)
        adam = SimpleNamespace(opt=SimpleNamespace(step=5))
        stats = train_colocated(plan, adam, {}, None, False, 1., 1.)
        assert not stats["updated"] and stats["optimizer_step"] == 5 and not plan.batches, "空批仍前向或更新"
        wave.advantage[-1] = 1.
        plan = plan_training([wave], groups.dp_group, True, 8)
        assert plan.denominator == 14 and plan.counts == (1, 0) and len(plan.batches) == 1 - replica, "单侧空批异常"
        errors = []
        for zero in (True, False):
            tiny = TinyWire(parts[lane], groups, zero)
            for i, (norm, oracle) in enumerate(references):
                scale = (1 + replica) if i == 0 else (1 - replica)
                errors.append(tiny.check(scale, norm, oracle[lane], i == 0))
        return max(errors), check_fractional_clip(groups)
    except BaseException as exc:
        threaded.ProcessLocalGroup.exception_handle(exc)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def check_collectives(parts: list[Weights]) -> None:
    """背景：运行环境可能没有本机TCP权限。前因：跨进程Gloo会在创建套接字时失败。
    过程：用线程隔离的CPU通信组与共享内存存储并发检查八卡，超时主动终止通信。
    后果：不需要任何设备，能直接检查实际DP归约、裁剪与同步调用。
    """
    references = [dense_oracle(parts, factor / 1024) for factor in (3, 1)]
    store = dist.HashStore()
    bindings = SimpleNamespace(CDLL=lambda path: Mock(), c_int=ct.c_int, c_float=ct.c_float, c_void_p=ct.c_void_p)
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    threaded._install_threaded_pg()
    try:
        with patch.object(threaded.ProcessLocalGroup, "reduce", reduce_to_owner), patch.object(optim, "torch", cpu_tables()), \
                patch.object(optim, "ct", bindings), patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)), \
                patch.object(m1, "pack_wire", capture_head), ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, r, store, parts, references) for r in range(8)]
            try:
                done, pending = wait(futures, timeout=60)
                assert not pending, "八个线程的集合通信超时"
                for f in done:
                    if isinstance(f.exception(), Exception):
                        f.result()
                errors, clip_errors = zip(*(f.result() for f in futures), strict=True)
            except BaseException as exc:
                threaded.ProcessLocalGroup.exception_handle(exc)
                raise
    finally:
        threaded.ProcessLocalGroup.reset()
        threaded._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
    assert max(errors) < 1e-6 and max(clip_errors) < 1e-6, "完整梯度范数或裁剪绝对误差过大"
    print("CPU 8 ranks, 533/573 states, empty replica, synced bytes, NaN rejection OK, "
          f"max L2 error={max(errors):.3g}, fractional clip error={max(clip_errors):.3g}")
