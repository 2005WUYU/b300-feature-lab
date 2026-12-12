"""Assemble domain-specific rules in the original report order."""

from typing import List

from .models import KernelIsaRule
from .rules import compute, consistency, core, interconnect, memory, movement

ALL_KERNEL_ISA_RULES: List[KernelIsaRule] = [
    *core.RULES,
    *compute.RULES,
    *memory.RULES,
    *movement.RULES,
    *interconnect.RULES,
    *consistency.RULES,
]
