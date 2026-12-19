"""【建议Review阅读顺序第1/1步】旧转换入口与通用算子共享同一组CuTe函数和常量。"""

from pathlib import Path
import sys

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe import convert

sys.modules[__name__] = convert
