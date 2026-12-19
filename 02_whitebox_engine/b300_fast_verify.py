"""【建议Review阅读顺序第1/1步】保留独立CPU自检及原有指纹校验入口。"""

import json

import _legacy_root
from models.qwen35_35b_a3b.verifier import (
    CTAS, KEY_BYTES, KEY_PAIRS, M56, N, NT, P, PAGE, PAGES, FastVerifier,
    _kv, _pair64, damaged, default_library, packet, reference, selftest,
)


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
