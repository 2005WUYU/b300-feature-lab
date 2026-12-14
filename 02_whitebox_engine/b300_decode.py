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
from b300_decode_delta import DecodeDelta, MODES as DELTA, create as recurrent


@dataclass
class DecodePlan:
    """最多保存三项独立解码算子，分片工作区由对应注意力计划持有。"""
    attn: DecodeAttn | None
    delta: DecodeDelta | None
    ab: ct.CDLL | None


def arguments(parser: ArgumentParser) -> None:
    """背景：计时与采集共用命令行。前因：不同默认值会改变对照。
    过程：给三个入口注册同一组选项。后果：所有新路径默认关闭。
    """
    parser.add_argument("--decode-delta", choices=("off", *DELTA), default="off", help="35B解码原位递推")
    parser.add_argument("--decode-attn", choices=ATTENTION, default="off", help="35B解码注意力分片数")
    parser.add_argument("--decode-ab-fuse", action="store_true", help="35B解码一次求出两路小投影")


def flags(args: Namespace) -> list[str]:
    """背景：采集器经过两层启动。前因：漏传一项会改变被测图。
    过程：仅将明确开启的选项加入命令行。后果：空列表代表原始解码。
    """
    result = []
    if args.decode_delta != "off":
        result.extend(("--decode-delta", args.decode_delta))
    if args.decode_attn != "off":
        result.extend(("--decode-attn", args.decode_attn))
    if args.decode_ab_fuse:
        result.append("--decode-ab-fuse")
    return result


def build(args: Namespace) -> DecodePlan | None:
    """背景：64条回答共享单步图。前因：分片解码需可复用的FP32临时区。
    过程：只在采样卡建计划，按64行4头分配工作区。后果：关闭时不加载新动态库。
    """
    if not flags(args):
        return None
    return DecodePlan(attention(args.decode_attn, 64, 4),
                      recurrent(args.decode_delta) if args.decode_delta != "off" else None,
                      bind_ab() if args.decode_ab_fuse else None)
