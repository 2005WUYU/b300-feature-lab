"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：35B的10个完整注意力与30个线性注意力共用同一解码图。
前因：在捕获后加载库或更换地址不能修改已经捕获的CUDA节点。
过程：独立解析三项配置，在采样卡预先绑定各自的设备入口和临时区。
后果：训练卡与预填充均不依赖这些库，未选中的步骤仍走原路径。
"""
from argparse import ArgumentParser, Namespace
import ctypes as ct
from dataclasses import dataclass

from b300_decode_ab import bind_ab
from b300_decode_attn import DecodeAttn, MODES as ATTENTION, create as attention
from b300_decode_delta import DecodeDelta, ALL_MODES as DELTA, create as recurrent
from b300_decode_shared import bind_shared_moe
from b300_ep_dsmem import bind_route_dsmem
from b300_ep_nvfp4 import bind_ep_v9

TRAIN_AR_MODES = ("off", "borrow", "direct")


@dataclass
class DecodePlan:
    """保存独立解码算子与可选融合句柄，分片工作区由对应注意力计划持有。"""
    attn: DecodeAttn | None
    delta: DecodeDelta | None
    ab: ct.CDLL | None
    dsmem: ct.CDLL | None = None
    route_gemm: bool = False
    shared: ct.CDLL | None = None
    ep_v9: ct.CDLL | None = None


def arguments(parser: ArgumentParser, *, colocate: bool = False) -> None:
    """背景：计时与采集共用命令行。前因：不同默认值会改变对照。
    过程：给入口注册解码、策略头与训练保序归约选项。后果：所有新路径默认关闭。
    """
    parser.add_argument("--decode-delta", choices=("off", *DELTA), default="off", help="35B解码原位递推")
    parser.add_argument("--decode-attn", choices=ATTENTION, default="off", help="35B解码注意力分片数")
    parser.add_argument("--decode-ab-fuse", action="store_true", help="35B解码一次求出两路小投影")
    if not colocate:
        parser.add_argument("--decode-route-dsmem", action="store_true", help="35B解码启用4CTA硬件簇DSMEM单核路由")
        parser.add_argument("--decode-route-gemm", action="store_true", help="35B解码启用128块有序PDL路由投影")
    parser.add_argument("--decode-shared-fuse", action="store_true", help="35B解码启用零SplitK两核共享专家")
    if not colocate:
        parser.add_argument("--decode-ep-v9", action="store_true", help="仅64词NVFP4解码使用片表、直接取词与保序合并")
    else:
        parser.set_defaults(decode_route_dsmem=False, decode_route_gemm=False, decode_ep_v9=False)
    parser.add_argument("--fast-grpo-head", action="store_true", help="35B训练启用248K在线Softmax融合策略头")
    parser.add_argument("--train-allreduce", choices=TRAIN_AR_MODES, default="off", help="35B训练保序NVLink5全归约")


def flags(args: Namespace) -> list[str]:
    """背景：采集器经过两层启动。前因：漏传一项会改变被测图。
    过程：仅将明确开启的选项加入命令行。后果：空列表代表原始路径。
    """
    result = []
    if args.decode_delta != "off":
        result.extend(("--decode-delta", args.decode_delta))
    if args.decode_attn != "off":
        result.extend(("--decode-attn", args.decode_attn))
    if args.decode_ab_fuse:
        result.append("--decode-ab-fuse")
    if args.decode_route_dsmem:
        result.append("--decode-route-dsmem")
    if args.decode_route_gemm:
        result.append("--decode-route-gemm")
    if args.decode_shared_fuse:
        result.append("--decode-shared-fuse")
    if args.decode_ep_v9:
        assert vars(args).get("ep_nvfp4", False), "V9解码须先启用--ep-nvfp4"
        result.append("--decode-ep-v9")
    if args.fast_grpo_head:
        result.append("--fast-grpo-head")
    if args.train_allreduce != "off":
        result.extend(("--train-allreduce", args.train_allreduce))
    return result


def build(args: Namespace) -> DecodePlan | None:
    """背景：64条回答共享单步图。前因：分片解码需可复用的FP32临时区。
    过程：只在采样卡建计划，按64行4头分配工作区。后果：关闭时不加载新动态库。
    """
    route_gemm = bool(args.decode_route_gemm)
    need_dsmem = bool(args.decode_route_dsmem) or route_gemm
    if args.decode_ep_v9:
        assert vars(args).get("ep_nvfp4", False), "V9仅支持已打包的采样专家"
    has_decode = (args.decode_ep_v9 or args.decode_delta != "off" or args.decode_attn != "off" or
                  args.decode_ab_fuse or need_dsmem or args.decode_shared_fuse)
    if not has_decode:
        return None
    return DecodePlan(
        attention(args.decode_attn, 64, 4),
        recurrent(args.decode_delta) if args.decode_delta != "off" else None,
        bind_ab() if args.decode_ab_fuse else None,
        bind_route_dsmem(route_gemm) if need_dsmem else None,
        route_gemm,
        bind_shared_moe() if args.decode_shared_fuse else None,
        bind_ep_v9(route_gemm) if args.decode_ep_v9 else None,
    )
