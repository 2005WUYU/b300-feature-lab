"""【建议Review阅读顺序第1/1步】复用Qwen对端归约计划及其启动入口。"""

from _legacy_root import CACHE
from models.qwen35_35b_a3b.peer import (
    FUSED_PACKETS, MODES, WORDS, FusedPeer, Peer, _verify_fused, create_fused_peer,
    create_peer, decode_peer, fused_skip, publish,
)

LIB = CACHE / "peer_sum.so"
FUSED_LIB = CACHE / "decode_ar_norm.so"
