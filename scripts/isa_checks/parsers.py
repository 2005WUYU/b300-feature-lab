"""Parse disassembly into per-symbol opcode histograms, preserving empty kernels."""

import collections
import re
from typing import Dict, Optional, Tuple

NV_FUNC_HEADER_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
NV_SASS_INST_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P\d+\s+)?([A-Z0-9_]+(?:\.[A-Z0-9_]+)*)\b"
)

# Standard ELF / llvm-objdump symbol header: `0000000000001000 <_Z...kernel...>:`
OBJDUMP_FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
# Standard llvm-objdump instruction line for AMDGCN / MetaX xcore1002:
#   `   1004: 7e000200    v_fma_f32 v0, v1, v2` or `\tv_fma_f32 v0, v1, v2 // ...`
OBJDUMP_INST_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2,8}\s+)*)?([a-zA-Z][a-zA-Z0-9_.]*)\b"
)


def detect_disassembly_backend(dump_text: str) -> str:
    for line in dump_text.splitlines():
        if NV_FUNC_HEADER_RE.match(line) or "/*0000*/" in line:
            return "nvidia"
        if OBJDUMP_FUNC_HEADER_RE.match(line):
            return "metax"
    return "nvidia"


def parse_nvidia_sass_dump(sass_text: str) -> Dict[str, collections.Counter]:
    """Parse `cuobjdump --dump-sass` text into {mangled_symbol: Counter(opcode -> count)}."""
    kernels: Dict[str, collections.Counter] = {}
    current_func: Optional[str] = None

    for line in sass_text.splitlines():
        m_func = NV_FUNC_HEADER_RE.match(line)
        if m_func:
            current_func = m_func.group(1)
            if current_func not in kernels:
                kernels[current_func] = collections.Counter()
            continue

        if current_func is None:
            continue

        m_inst = NV_SASS_INST_RE.match(line)
        if m_inst:
            full_mnemonic = m_inst.group(1).upper()
            base_op = full_mnemonic.split(".")[0]
            kernels[current_func][base_op] += 1
            if full_mnemonic != base_op:
                kernels[current_func][full_mnemonic] += 1

    return kernels


def parse_metax_objdump(asm_text: str) -> Dict[str, collections.Counter]:
    """Parse MetaX `mxcc` / `llvm-objdump -d` text into {mangled_symbol: Counter(opcode -> count)}."""
    kernels: Dict[str, collections.Counter] = {}
    current_func: Optional[str] = None

    for line in asm_text.splitlines():
        m_func = OBJDUMP_FUNC_HEADER_RE.match(line)
        if m_func:
            current_func = m_func.group(1)
            if current_func not in kernels:
                kernels[current_func] = collections.Counter()
            continue

        if current_func is None:
            continue

        stripped = line.strip()
        if not stripped or stripped.startswith(("//", ";", ".", "#")):
            continue

        m_inst = OBJDUMP_INST_RE.match(line)
        if m_inst:
            full_mnemonic = m_inst.group(1).lower()
            if full_mnemonic in ("file", "disassembly", "section"):
                continue
            kernels[current_func][full_mnemonic] += 1
            prefix = full_mnemonic.split("_")[0]
            kernels[current_func][f"{prefix}_*"] += 1

    return kernels


def parse_isa_dump(
    dump_text: str, backend: str = "auto"
) -> Tuple[str, Dict[str, collections.Counter]]:
    resolved = detect_disassembly_backend(dump_text) if backend == "auto" else backend
    if resolved == "metax":
        return "metax", parse_metax_objdump(dump_text)
    return "nvidia", parse_nvidia_sass_dump(dump_text)
