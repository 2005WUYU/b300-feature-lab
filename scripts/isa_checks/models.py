"""The portable rule format and its per-kernel verification result."""

import dataclasses
from typing import Tuple


@dataclasses.dataclass(frozen=True)
class KernelIsaRule:
    domain: str
    kernel_substring: str
    nvidia_opcodes: Tuple[str, ...]
    nvidia_min_count: int
    metax_opcodes: Tuple[str, ...]
    metax_min_count: int
    min_nvidia_sm: int = 80
    description: str = ""
    max_nvidia_sm: int = 999


@dataclasses.dataclass
class RuleCheckResult:
    rule_name: str
    domain: str
    kernel_substring: str
    matched_kernels: int
    satisfied_kernels: int
    passed: bool
    detail: str
