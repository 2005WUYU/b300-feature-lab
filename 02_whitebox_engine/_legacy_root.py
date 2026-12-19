"""【建议Review阅读顺序第1/1步】让独立脚本按包名导入规范实现，保留旧库的搜索目录。"""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 旧配置仍从ablation和prepare_assets读取，独立测试可能只提供前两个编号目录。
ABLATION = ROOT / "03_countdown_ablation"
if str(ABLATION) not in sys.path:
    sys.path.append(str(ABLATION))

# 整模块别名和直接导出的绑定均通过规范库解析器读取此默认值。
CACHE = Path(os.environ.setdefault("B300_KERNEL_DIR", str(ROOT / ".lab/cache")))
