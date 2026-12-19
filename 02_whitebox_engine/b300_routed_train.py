"""【建议Review阅读顺序第1/1步】让采集器与训练主干始终读写同一七参数入口。"""

import sys

import _legacy_root
from models.qwen35_35b_a3b import routed_train

sys.modules[__name__] = routed_train
