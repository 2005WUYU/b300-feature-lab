"""Select and execute a disassembler for an on-disk binary."""

import os
import shutil
import subprocess
from typing import Tuple


def dump_binary_disassembly(
    binary_path: str,
    backend: str,
    cuobjdump_bin: str = "cuobjdump",
    objdump_bin: str = "llvm-objdump",
) -> Tuple[str, str]:
    if not os.path.exists(binary_path):
        raise FileNotFoundError(f"Binary not found: {binary_path}")

    chosen = backend
    if chosen == "auto":
        if shutil.which(cuobjdump_bin):
            chosen = "nvidia"
        elif shutil.which(objdump_bin):
            chosen = "metax"
        else:
            chosen = "nvidia"

    if chosen == "nvidia":
        command = [cuobjdump_bin, "--dump-sass", binary_path]
    else:
        chosen = "metax"
        command = [objdump_bin, "-d", binary_path]
    proc = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    return chosen, proc.stdout
