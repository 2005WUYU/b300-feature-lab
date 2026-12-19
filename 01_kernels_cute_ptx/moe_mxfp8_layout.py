"""【建议Review阅读顺序第1/1步】复用通用布局，旧分片默认在本卡保存64个专家。"""

from pathlib import Path
import sys

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe.layout import (
    BLOCK_K, GRID_N, ROWS, SF_COLS_STAGE, SF_SCALE, SF_TYPE, THREADS, TMEM_COLS,
    buffer_ptr, check_coordinates, drain_tma, interleave_gate_up_blocks, make_mxf8f6f4_mma,
    make_panel_tma, make_pipeline, make_ptr, make_sf_copy_mx, output_map, output_stage, reduce_tile, store_tma,
)

EXPERTS = 64
