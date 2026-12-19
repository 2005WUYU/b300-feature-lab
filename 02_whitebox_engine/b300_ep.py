"""【建议Review阅读顺序第1/1步】保留FP4采样和动态路由入口，复用Qwen分片与原精度算子。"""

import ctypes as ct

import torch

from _legacy_root import CACHE
from b300_ops import Layout
from models.qwen35_35b_a3b import PREFIX, TP, Weights, ep
from models.qwen35_35b_a3b.ep import (
    INNER, LOCAL, MODES, TOP, WIDTH, Exchange, Shard, allocate, bind, count_layout, load_shard,
    merge, move, reduce, select, shared, sorted_layout, warp_top8,
)
from b300_ep_dsmem import route_dsmem
import b300_ep_fp8

LIB = CACHE / "ep_route.so"


def project(x: torch.Tensor, layout: Layout, shard: Shard, vector: bool) -> torch.Tensor:
    """背景：两次乘法共用64段结束位置。前因：尾行必须屏蔽。
    过程：依次派发、上投影、激活和下投影。后果：仅压缩采样读取NVFP4专家。
    """
    if shard.packed is not None:
        assert not torch.is_grad_enabled(), "压缩路由仅支持采样"
        from b300_ep_nvfp4 import project_nvfp4
        return project_nvfp4(x, layout, shard.packed, shard.lib if vector else None)
    return ep.project(x, layout, shard, vector)


@torch.no_grad()
def local(x: torch.Tensor, shard: Shard, mode: str, dest: torch.Tensor,
          side: torch.cuda.Stream | None = None, dsmem: ct.CDLL | None = None,
          route_gemm: bool = False, shared_lib: ct.CDLL | None = None, ep_v9: ct.CDLL | None = None,
          decode: bool = True) -> Layout:
    """背景：路由每步变化。前因：64词压缩采样可在路由时直接生成片表。
    过程：仅解码用FP8原词直读，合并前等待共享侧流。后果：预填充保留原精度。
    """
    assert mode in MODES and dest.data_ptr() != x.data_ptr(), "不允许未知路径或覆盖输入"
    main = torch.cuda.current_stream()
    overlap = side is not None and shard.rank == shard.layer % TP
    if overlap:
        assert side.device == x.device and side != main, "侧流须独立且在本卡"
        side.wait_stream(main)
        with torch.cuda.stream(side):
            extra = shared(x, shard, shared_lib)
    use_vector = mode != "torch"
    v9 = ep_v9 if shard.packed is not None and use_vector and x.size(0) == 64 else None
    if v9 is not None:
        from b300_ep_nvfp4 import merge_v9, project_v9
    work = x.new_empty((120,), dtype=torch.int32) if v9 is not None else None  # [J | 120 | i32 | 有效片表]
    clustered = dsmem is not None and x.size(0) <= 64 and mode in ("hist", "warp")
    if clustered:
        prob, _, order, inv, ends = route_dsmem(x, shard.weights["gate.weight"], shard.rank, dsmem, route_gemm, v9, work)
        layout = Layout(order, inv, ends)
    else:
        ids, prob = select(x, shard.weights["gate.weight"], shard.lib if mode == "warp" else None)
        layout = count_layout(ids, shard.rank, shard.lib) if mode in ("hist", "warp") else sorted_layout(ids, shard.rank)
    fp8 = shard.fp8 if decode and len(x) <= b300_ep_fp8.MAX_TOKENS else None
    if fp8 is not None:
        rows = b300_ep_fp8.project_fp8_v10(x, layout.order, layout.ends, fp8.layer, fp8.workspace.prefix(len(x)), bm=16)
    elif v9 is not None:
        rows = project_v9(x, layout.order, layout.ends, shard.packed, work, clustered, v9)
    else:
        rows = project(x, layout, shard, use_vector)
    if overlap:
        main.wait_stream(side)
        extra.record_stream(main)
    else:
        extra = shared(x, shard, shared_lib)
    if fp8 is not None:
        b300_ep_fp8.combine_fp8_v10(rows, layout.inverse, prob, extra, dest, fp8.layer.lib)
    elif v9 is None:
        merge(rows, layout, prob, extra, dest, shard.lib, use_vector)
    else:
        merge_v9(rows, layout.inverse, prob, extra, dest, v9)
    return layout
