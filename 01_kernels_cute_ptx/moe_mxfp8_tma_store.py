"""【建议Review阅读顺序第1/1步】旧TMA回写入口复用通用布局与流水线操作。"""

from pathlib import Path
import sys

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe.layout import ROWS, drain_tma, output_map, output_stage, store_tma
