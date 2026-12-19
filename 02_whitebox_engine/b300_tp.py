"""【建议Review阅读顺序第1/1步】保留稠密分片与多播缓冲，普通通信和35B切片复用规范实现。"""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

import _legacy_root
from b300_ops.comm import ParallelSum, bind_multimem, exchange as _exchange, tp4_multimem_sum
from models.qwen35_35b_a3b import PREFIX, TP, Weights
from models.qwen35_35b_a3b.mesh import embed
from models.qwen35_35b_a3b.weights import COLUMNS, KV, PER_HEAD, REPLICATED, ROWS, SENSITIVE, copies as _copies, read_mesh_part


def copies(name: str, tied: bool) -> int:
    """背景：两种词表绑定的KV复制数不同。前因：旧接口要求显式指定绑定状态。
    过程：按原参数查询规范分片规则。后果：梯度按正确的副本数归一化。"""
    return _copies(name, tied)


def select(name: str, x: torch.Tensor, rank: int) -> torch.Tensor:
    """背景：DeltaNet的拼接投影依次有2048行Q、2048行K、4096行V。
    前因：卷积和线性投影必须抽取完全相同的通道，输出投影则要沿输入列切分。
    过程：按名字显式区分三段抽取、整行、整列和复制，未知参数直接失败。
    后果：同一张卡的门、衰减和归一化对应同一组头。
    """
    if name.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        assert x.size(0) == 8192, "QKV与卷积通道必须同为8192"
        q = x[rank * 512:(rank + 1) * 512]  # [K,H | 512,2560 | bf16 | 第1段]
        k = x[2048 + rank * 512:2048 + (rank + 1) * 512]  # [K,H | 512,2560 | bf16 | 第2段]
        v = x[4096 + rank * 1024:4096 + (rank + 1) * 1024]  # [V,H | 1024,2560 | bf16 | 第3段]
        return torch.cat((q, k, v), dim=0)  # [2K+V,H | 2048,2560或2048,1,4 | bf16 | 连续]
    if name == "norm.weight" or name.endswith(REPLICATED + PER_HEAD):
        return x
    assert name.endswith(ROWS + COLUMNS), f"4B未定义分片规则{name}"
    dim = 1 if name.endswith(COLUMNS) else 0
    width, rem = divmod(x.size(dim), TP)
    assert rem == 0, f"{name}不能被TP4整除"
    return x.narrow(dim, rank * width, width)


@torch.no_grad()
def partition(full: Weights, rank: int) -> tuple[Weights, torch.Tensor]:
    """背景：4B有426份独立文本参数，48个敏感张量按FP32保留。
    前因：只打包BF16会损坏衰减系数，按字典原顺序也可能造成两进程偏移不同。
    过程：先按键名排序，再把长度不足32字节整数倍的参数放到末尾，输出头别名最后恢复。
    后果：后续跨卡只需传输1个连续缓冲区，新权重直接到达原有张量地址。
    """
    assert 0 <= rank < TP and full["lm_head.weight"] is full["embed_tokens.weight"], "4B要求TP4共享词表"
    parts = {key: select(key, full[key], rank) for key in sorted(full) if key != "lm_head.weight"}
    assert len(parts) == 426, "4B独立参数数量错误"
    total = sum(t.nbytes for t in parts.values())
    wire = torch.empty(total, device="cuda", dtype=torch.uint8)  # [B | 2103142528 | uint8 | 按参数连续打包]
    weights, offset = {}, 0
    # 每层8个BF16的dt_bias占16字节，把这些分片集中到尾部，保证所有MLP权重可按256位加载。
    for key in sorted(parts, key=lambda name: parts[name].nbytes % 32):
        part = parts[key]
        buf = wire[offset:offset + part.nbytes].view(part.dtype)  # [E | 5242880 | bf16或fp32 | 同址]
        local = buf.reshape(part.shape)  # [N,K | 2048,2560 | bf16或fp32 | 连续行主序]
        align = 32 if ".mlp." in key else 16
        assert local.data_ptr() % align == 0, f"{key}的字节偏移不满足{align}字节对齐"
        local.copy_(part)
        weights[key] = local.detach()
        offset += part.nbytes
    weights["lm_head.weight"] = weights["embed_tokens.weight"]
    return weights, wire


def switch_buffer(group: dist.ProcessGroup) -> tuple:
    """背景：64条轨迹的单步残差共有327680字节，4卡分别负责81920字节。
    前因：多播地址必须绑定同尺寸对称区，普通分配器不能保证地址对应。
    过程：预先分配单步缓冲区，核验机器码，并用本卡编号验证四卡和。
    后果：每一次残差归约复用固定地址，屏障包围多播指令，进入采样图。
    """
    from multimem import LIBRARY, audit_sass

    library = bind_multimem(explicit=LIBRARY)
    audit_sass(LIBRARY)
    buf = symm.empty((64, 1, 2560), dtype=torch.bfloat16, device=torch.device("cuda", torch.cuda.current_device()))
    mapping = symm.rendezvous(buf, group)
    buf.fill_(1 + group.rank())
    tp4_multimem_sum(buf, group, True, mapping, library)
    assert (buf == 10).all().item(), "多播地址未对应到正确的4个分片"
    return buf, mapping, library


def exchange(x: torch.Tensor, group: dist.ProcessGroup | None, reverse: bool, switch: tuple | None = None) -> torch.Tensor:
    """背景：单卡参考和四卡主干共用前向代码。
    前因：采样图内无需建立反向边，单卡不能调用分布式接口。
    过程：单卡直接返回，四卡按需要选择前向或反向求和。
    后果：保留单卡参考入口以验证分片语义。
    """
    if group is None:
        return x
    if switch is not None:
        buf, mapping, library = switch
        assert not reverse and not torch.is_grad_enabled() and buf.shape == x.shape, "仅替换解码残差归约"
        buf.copy_(x)
        tp4_multimem_sum(buf, group, True, mapping, library)
        return buf
    return _exchange(x, group, reverse)
