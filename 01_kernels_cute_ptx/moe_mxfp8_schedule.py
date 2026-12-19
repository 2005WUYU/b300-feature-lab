"""【建议Review阅读顺序第1/1步】旧调度入口沿用分组矩阵乘的网格和专家分块顺序。"""

from pathlib import Path
import sys

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe.mgrouped import GRID_N, SWIZZLE_GROUPS, cyclic_grid, expert_tile
