"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/4步】
背景：4B的4个KV头恰好每卡1个，词表每卡62080行，DeltaNet每卡4个K头和8个V头。
前因：直接把8192行QKV切成4段会让第0卡只有Q，词表双计会重复更新共享权重。
过程：按算子布局切出连续分片，把所有独立参数映射到同一个字节缓冲区，明确前反向归约位置。
后果：训练与采样的同号分片逐字节对应，权重更新不会改变图捕获时的地址。
"""

import ctypes as ct

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.distributed._symmetric_memory as symm

from ablation import TP, v12
from multimem import LIBRARY, audit_sass, tp4_sum

Weights = dict[str, torch.Tensor]
PREFIX = "model.language_model."
KV = (".self_attn.k_proj.weight", ".self_attn.v_proj.weight")
SENSITIVE = ("linear_attn.A_log", "linear_attn.norm.weight")
PER_HEAD = (".linear_attn.norm.weight", ".self_attn.q_norm.weight", ".self_attn.k_norm.weight")
REPLICATED = (".input_layernorm.weight", ".post_attention_layernorm.weight")
COLUMNS = (".down_proj.weight", ".out_proj.weight", ".o_proj.weight")
ROWS = ("embed_tokens.weight", ".gate_proj.weight", ".up_proj.weight", ".q_proj.weight", ".k_proj.weight",
        ".v_proj.weight", ".in_proj_z.weight", ".in_proj_a.weight", ".in_proj_b.weight", ".A_log", ".dt_bias")


def copies(name: str, tied: bool) -> int:
    """背景：词表按行切分，35B双KV头各有两份，其余共享归一化和路由各有四份。
    前因：全局平方和只应计入每个逻辑参数一次。
    过程：按同步后的副本数返回除数，共享专家由单卡持有。
    后果：分片范数与合并成完整模型后的范数一致。
    """
    if name == "norm.weight" or name.endswith(PER_HEAD + REPLICATED + (".mlp.gate.weight",)):
        return TP
    if not tied and name.endswith(KV):
        return 2
    return 1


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


def read_mesh_part(shard: safe_open, key: str, rank: int) -> torch.Tensor | None:
    """背景：35B的共享专家按层分配，路由专家按编号分片，双KV头成对复制。
    前因：先读出整块专家或以普通TP规则切KV会破坏内存或头布局。
    过程：在CPU文件映射上选本卡区间，其余投影复用按头切分。
    后果：导出验证与实际加载使用同一个分片入口，未归属的参数不占存储。
    """
    name = key.removeprefix(PREFIX)
    if ".mlp.shared_expert" in name and int(name.split(".")[1]) % TP != rank:
        return None
    if ".mlp.experts." in name:
        x = shard.get_slice(key)[rank * 64:(rank + 1) * 64]
        assert x.shape in ((64, 1024, 2048), (64, 2048, 512)), "专家分片形状不符"
    elif name.endswith(KV):
        first = rank // 2 * 256
        x = shard.get_slice(key)[first:first + 256]
        assert x.shape == (256, 2048), "每对卡复制一个完整KV头"
    elif ".mlp." in name:
        x = shard.get_tensor(key)
    else:
        layout = "embed_tokens.weight" if name == "lm_head.weight" else name
        x = select(layout, shard.get_tensor(key), rank)
    if name.endswith(SENSITIVE):
        x = x.float()
    assert x.dtype == (torch.float32 if name.endswith(SENSITIVE) else torch.bfloat16), "分片精度不符"
    return x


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


class ParallelSum(torch.autograd.Function):
    """背景：TP4中的4个输出投影相加后得到相同的残差输入。
    前因：对已经复制的梯度再求和会把梯度放大4倍。
    过程：行并行只在前向归约，列并行只在反向归约。
    后果：每个子层的复制输入只收到一次完整梯度。
    """

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, group: dist.ProcessGroup, reverse: bool) -> torch.Tensor:
        """背景：每卡的1024列投影产生一份宽2560的部分和。
        前因：只有部分和需要前向求和。
        过程：记录方向，仅对行并行输出归约。
        后果：残差相加之前各卡具有同一结果。
        """
        ctx.group, ctx.reverse = group, reverse
        if reverse:
            return x
        y = x.clone()
        dist.all_reduce(y, group=group)
        return y

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> tuple:
        """背景：按头切分的4组输入投影独立产生输入梯度。
        前因：残差梯度已经完整，不能与4个局部梯度一起归约。
        过程：只在投影输入边界归约局部梯度。
        后果：归一化和残差收到完整的梯度。
        """
        if ctx.reverse:
            grad = grad.contiguous().clone()
            dist.all_reduce(grad, group=ctx.group)
        return grad, None, None


def switch_buffer(group: dist.ProcessGroup) -> tuple:
    """背景：64条轨迹的单步残差共有327680字节，4卡分别负责81920字节。
    前因：多播地址必须绑定同尺寸对称区，普通分配器不能保证地址对应。
    过程：预先分配单步缓冲区，核验机器码，并用本卡编号验证四卡和。
    后果：每一次残差归约复用固定地址，屏障包围多播指令，进入采样图。
    """
    library = ct.CDLL(str(LIBRARY))
    library.launch_tp4.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_void_p]
    library.launch_tp4.restype = ct.c_int
    audit_sass(LIBRARY)
    buf = symm.empty((64, 1, 2560), dtype=torch.bfloat16, device=torch.device("cuda", torch.cuda.current_device()))
    mapping = symm.rendezvous(buf, group)
    buf.fill_(1 + group.rank())
    tp4_sum(buf, group, v12, mapping, library, [], 0)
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
        tp4_sum(buf, group, v12, mapping, library, [], 0)
        return buf
    if x.requires_grad and torch.is_grad_enabled():
        return ParallelSum.apply(x, group, reverse)
    if not reverse:
        dist.all_reduce(x, group=group)
    return x


def embed(ids: torch.Tensor, table: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """背景：第62080号词只属于第1卡。
    前因：夹紧局部索引但不屏蔽越界行会把首尾行错误加到其他词上。
    过程：本卡取有效词向量，其余置零，按位置求和。
    后果：反向时同一词仅在所属卡收到输入梯度。
    """
    if group is None:
        return F.embedding(ids, table)
    size = table.size(0)
    indices = ids - group.rank() * size  # [B,T | 64,141 | int64 | 本地编号]
    mask = (indices >= 0) & (indices < size)  # [B,T | 64,141 | bool | 属于本卡]
    local = F.embedding(indices.clamp(0, size - 1), table) * mask.unsqueeze(-1)
    return exchange(local, group, False)
