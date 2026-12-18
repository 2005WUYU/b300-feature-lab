"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：训练侧573份原精度参数每步更新，采样侧只消费493份原精度参数和40组量化矩阵。
前因：若先在采样卡创建完整BF16模型，再绑定压缩视图，分片存储会重复驻留。
过程：从CPU切片获取布局，独立推理按层量化，闭环直接将导出区视图交给采样模型。
后果：训练和采样复用确定性的非专家偏移，量化区在所有图重放中保持同址。
"""
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ablation import TP
from b300_ep_nvfp4 import LAYERS, bind_nvfp4, pack_layer
from b300_ipc_nvfp4 import COMPACT_BYTES, CompactWire, bind_compact_views, build_compact_layout
from b300_ipc_nvfp4 import close_compact_pair, open_compact_pair, publish_compact_nvfp4, verify_compact
from b300_mesh import SHARD_BYTES, assemble_mesh, load_mesh, load_parts
from b300_micro_rl import close_pair, exported, open_pair, refresh


@torch.no_grad()
def load_inference(folder: Path, group: dist.ProcessGroup) -> tuple:
    """背景：独立四卡推理没有对端训练卡。前因：完整BF16分片会造成16GB额外常驻。
    过程：从CPU将493个普通参数复制到固定地址，逐层暂存384MiB专家并原地打包。
    后果：所有临时BF16专家在返回前解除引用，采样模型只保留压缩分片。
    """
    rank = group.rank()
    cfg, parts = load_parts(folder, rank)
    wire = torch.empty(COMPACT_BYTES, device="cuda", dtype=torch.uint8)  # [B | 5796260352 | u8 | 压缩连续区]
    lib = bind_nvfp4()
    compact = bind_compact_views(build_compact_layout(parts, rank), wire, lib)
    for name, dst in compact.weights.items():
        dst.copy_(parts[name])
    for i in range(LAYERS):
        prefix = f"layers.{i}.mlp.experts."
        pack_layer(parts[prefix+"gate_up_proj"].cuda(), parts[prefix+"down_proj"].cuda(), lib, compact.layers[i])
    return cfg, compact.weights, wire, assemble_mesh(compact.weights, group, compact.layers)


@dataclass
class Transfer:
    """压缩发布时持有固定分片和两条独立流，原精度传输对照仅在采样卡保存字节布局。"""
    mode: str
    chunk: int
    compact: CompactWire
    compute: torch.cuda.Stream
    copy: torch.cuda.Stream
    raw: list
    received: torch.Tensor | None = None
    checker: object | None = None
    digest_ms: float = 0.0


def arguments(parser: ArgumentParser) -> None:
    """背景：路由专家计算与传输可分别启用。前因：解码加速不能归入IPC收益。
    过程：关闭压缩时保留完整分片同步，显式支持整块或流水。后果：默认不改原路径。
    """
    parser.add_argument("--ep-nvfp4", action="store_true", help="35B采样路由专家按16权重一组量化")
    parser.add_argument("--fast-verify", action="store_true")
    parser.add_argument("--compact-ipc", choices=("off", "bulk", "pipelined"), default="off")
    parser.add_argument("--ipc-chunk", type=int, choices=(4, 8), default=8, help="流水直推每段量化的层数")


def flags(args: Namespace) -> list[str]:
    """背景：采集与训练需要一致的参数。前因：压缩分片必须由量化路径消费。
    过程：核对两个开关的依赖关系并生成显式参数。后果：未启用时不额外加载动态库。
    """
    fast = vars(args).get("fast_verify", False)
    assert not fast or args.compact_ipc in ("bulk", "pipelined"), "快验只支持压缩发布"
    assert args.ep_nvfp4 or args.compact_ipc == "off", "压缩IPC需要开启采样NVFP4"
    if not args.ep_nvfp4:
        return []
    return (["--fast-verify"] if fast else []) + ["--ep-nvfp4", "--compact-ipc", args.compact_ipc, "--ipc-chunk", str(args.ipc_chunk)]


def training_views(parts: dict, compact: CompactWire) -> dict:
    """背景：493份非专家参数本身就是压缩分片的前缀，80份专家仍需原精度反传。
    前因：再建立完整连续副本会重复存储非专家权重并需要逐步复制。
    过程：按原顺序绑定前缀视图，只为原精度路由专家单独分配CUDA存储。
    后果：AdamW原位写入的非专家参数直接用于DMA，量化只读更新完的专家。
    """
    weights = {}
    for key in sorted(parts, key=lambda k: (parts[k].nbytes % 32, k)):
        if key in compact.weights:
            dst = compact.weights[key]
            dst.copy_(parts[key])
        else:
            assert ".mlp.experts." in key, "非专家参数没有导出地址"
            dst = parts[key].contiguous().cuda()
        weights[key] = dst.detach()
    assert len(weights) == 573 and sum(t.nbytes for t in weights.values()) == SHARD_BYTES, "训练参数不全"
    return weights


@torch.no_grad()
def open_mesh(args: Namespace, rank: int, group: dist.ProcessGroup) -> tuple:
    """背景：整块路径由训练卡导出，直推路径由采样卡反向导出。
    前因：采样卡只需从模型索引获知形状，提前复制BF16专家会增加约15GiB显存。
    过程：独立构建同号分片的偏移表，导出端使用cudaMalloc别名，导入端建立本地同型区。
    后果：第一次发布在图预热前完成，训练用原权重，采样直接从压缩传输区读取。
    """
    device = torch.device("cuda", rank)
    training = rank < TP
    if not args.ep_nvfp4:
        source = open_pair(rank, device, SHARD_BYTES) if args.direct_ipc else 0
        backing = exported(source, SHARD_BYTES, device) if training and source else None
        cfg, w, wire, mesh = load_mesh(args.model_dir, group, backing)
        return cfg, w, wire, mesh, source, None
    reverse = args.compact_ipc == "pipelined"
    raw = args.compact_ipc == "off"
    source = open_pair(rank, device, SHARD_BYTES) if raw else open_compact_pair(rank, device, reverse=reverse)
    if raw and training:
        backing = exported(source, SHARD_BYTES, device) if args.direct_ipc else None
        cfg, w, wire, mesh = load_mesh(args.model_dir, group, backing)
        return cfg, w, wire, mesh, source, None
    cfg, parts = load_parts(args.model_dir, group.rank())
    if not raw and training != reverse:
        wire = exported(source, COMPACT_BYTES, device)
    else:
        wire = torch.empty(COMPACT_BYTES, dtype=torch.uint8, device=device)  # [B | 5796260352 | u8 | 压缩连续区]
    layout = build_compact_layout(parts, group.rank())
    compact = bind_compact_views(layout, wire, bind_nvfp4(), source)
    spans = []
    if raw:
        for k in sorted(parts, key=lambda k: (parts[k].nbytes % 32, k)):
            spans.append((k, parts[k].nbytes, parts[k].shape, parts[k].dtype))
    w = training_views(parts, compact) if training else compact.weights
    mesh = assemble_mesh(w, group, None if training else compact.layers)
    transfer = Transfer(args.compact_ipc, args.ipc_chunk if reverse else 0, compact,
                        torch.cuda.Stream(), torch.cuda.Stream(), spans)
    if vars(args).get("fast_verify", False):
        from b300_fast_verify import FastVerifier
        transfer.checker = FastVerifier(wire, args.steps)
    return cfg, w, wire, mesh, source, transfer


def local_pack(data: torch.Tensor, transfer: Transfer) -> None:
    """背景：只启用量化计算的对照仍通过原IPC传输完整BF16分片。
    前因：整块接收区不能交给捕获了压缩视图的图直接读取。
    过程：按原始偏移解读临时传输区，将非专家复制到前缀，专家原位量化到静态视图。
    后果：临时区不在模型或图中保留，重新打包时间单列。
    """
    offset, matrices = 0, {}
    compact = transfer.compact
    for name, size, shape, dtype in transfer.raw:
        block = data[offset:offset+size].view(dtype)  # [E | 134217728 | bf16或fp32 | 连续字节别名]
        value = block.reshape(shape)  # [E,N,K | 64,1024,2048 | bf16 | 对应原分片形状]
        offset += size
        if name in compact.weights:
            compact.weights[name].copy_(value)
        else:
            matrices[name] = value
    assert offset == SHARD_BYTES and len(matrices) == LAYERS*2, "原精度分片长度错误"
    for i, layer in enumerate(compact.layers):
        key = f"layers.{i}.mlp.experts."
        pack_layer(matrices[key+"gate_up_proj"], matrices[key+"down_proj"], layer.lib, layer)


@torch.no_grad()
def update(rank: int, source: int, wire: torch.Tensor, weights: dict, transfer: Transfer | None, direct: bool,
           publication: int = 0, tail_start: float | None = None) -> float:
    """背景：原精度和压缩传输均需独立NCCL逐字节复核。
    前因：原精度传输后才量化时，采样端重新打包不能算作链路耗时。
    过程：原版直接刷新，临时全量对照在采样卡另行打包，压缩路径按块发布。
    后果：压缩刷新包括训练侧40层量化以及全部流和设备间等待，返回值排除独立校验。
    """
    # 新开关将版本核对计入刷新。原精度路径仍由refresh内部拆分传输与校验。
    control = (time.perf_counter() - tail_start) * 1000 if tail_start is not None else 0.0
    if transfer is None:
        return control + refresh(rank, source, wire, True, direct)
    if transfer.mode == "off":
        assert rank >= TP, "仅采样卡需要临时接收区"
        received = wire.new_empty(SHARD_BYTES)  # [B | 17372518816 | u8 | 原精度临时接收区]
        elapsed = refresh(rank, source, received, True, direct)
        transfer.received = received
        return control + elapsed
    compact = transfer.compact
    assert compact.wire is wire and compact.source == source, "压缩分片地址发生变化"
    elapsed = publish_compact_nvfp4(rank, source, compact, weights if rank < TP else None,
                                   compact.layers[0].lib, transfer.compute, transfer.copy,
                                   source if transfer.mode == "pipelined" else 0, transfer.chunk)
    if tail_start is not None:
        elapsed = (time.perf_counter() - tail_start) * 1000
    verify(rank, transfer, publication)
    return elapsed


def verify(rank: int, transfer: Transfer, publication: int) -> None:
    """背景：串行和分段路径均在复制结束且八卡会合后调用。
    前因：重复发布会消耗新的指纹密钥，版本不变的跳过批不应进入核验。
    过程：按配置做独立整片核验或首轮全检与后续指纹核验。后果：两条路径共用发布序号语义。
    """
    compact, checker = transfer.compact, transfer.checker
    if checker is None:
        verify_compact(rank, compact)
        return
    assert checker.wire is compact.wire, "快验地址已失效"
    compact.verify_ms = 0.0
    transfer.digest_ms = 0.0
    if publication == 0:
        checker.full()
    else:
        transfer.digest_ms = checker.check(publication)


def close(rank: int, source: int, mode: str) -> None:
    """背景：直推时训练卡是导入端。前因：提前释放会使对端仍持有无效映射。
    过程：先关闭导入端，再经全局屏障释放导出区。后果：两种方向均按实际所有者释放。
    """
    if mode == "off":
        close_pair(rank, source)
    else:
        close_compact_pair(rank, source, mode == "pipelined")


@torch.no_grad()
def repack(transfer: Transfer | None) -> None:
    """背景：仅量化计算的对照需要先收全片再重新编码。前因：异步打包会将时间移到下一轮。
    过程：采样卡从临时分片生成量化区，八卡等待打包完成。后果：该段独立归入重打包时间。
    """
    if transfer is not None:
        assert transfer.received is not None, "缺少原精度临时分片"
        local_pack(transfer.received, transfer)
        transfer.received = None
    dist.barrier()
    torch.cuda.synchronize()


def measurements(transfer: Transfer | None) -> dict:
    '''背景：两种核验路径的计时范围不同。前因：覆盖相同字段会误报逐字节复核。
    过程：分别记录完整传输与指纹耗时。后果：保留原始刷新口径。'''
    if transfer is None:
        return {}
    if transfer.checker is None:
        return {"nccl_verify_ms": transfer.compact.verify_ms}
    return dict(nccl_verify_ms=0.0, fingerprint_ms=transfer.digest_ms,
                verify_kind="full_coverage_digest", publication=transfer.checker.seq)


def verify_end(transfer: Transfer | None, info: dict | None) -> None:
    '''背景：最后一批可能同分。前因：按更新数推断结束会漏检。
    过程：全部进程在主循环外再核对整片。后果：释放映射前确认最终版本。'''
    if transfer is None or transfer.checker is None:
        return
    start = time.perf_counter()
    transfer.checker.full()
    if info is not None:
        info.update(full_edges=2, fingerprint_publications=transfer.checker.seq,
                    end_verify_ms=(time.perf_counter()-start)*1000)
    transfer.checker = None
