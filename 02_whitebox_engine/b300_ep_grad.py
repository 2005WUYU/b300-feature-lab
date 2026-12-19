"""【建议Review阅读顺序第1/1步】让反向钩子和训练端访问同一模块。"""

import sys

from _legacy_root import CACHE
from models.qwen35_35b_a3b import ep_grad

ep_grad.LIB = CACHE / "ep_route.so"
sys.modules[__name__] = ep_grad
