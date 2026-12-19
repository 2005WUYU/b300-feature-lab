"""【建议Review阅读顺序第1/1步】复用Qwen硬件簇路由与片表绑定。"""

from _legacy_root import CACHE
from models.qwen35_35b_a3b.decode import LOCAL, TOP, WIDTH, bind_route_dsmem, route_dsmem

LIB = CACHE / "ep_route_dsmem.so"
