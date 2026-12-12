"""Compile-only isolated opcodes, no descriptor execution."""

import sys, subprocess, pathlib, csv, re

p = pathlib.Path(sys.argv[1])
p.mkdir()
with (p / "support.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow("arch group kind passed sasstoken".split())
    for arch in "sm_100a sm_100f sm_103a sm_103f sm_103".split():
        for gp in (1, 2):
            for op in "f16 i8 mxf4nvf4 mxf4".split():
                key = f"{arch}_{gp}_{op}"
                sf = op.startswith("mx")
                suffix = (
                    (
                        ".block_scale.scale_vec::4X"
                        if op == "mxf4nvf4"
                        else ".block_scale.scale_vec::2X"
                    )
                    if sf
                    else ""
                )
                ext = ", [c], [e]" if sf else ""
                text = f""".version 9.0
.target {arch}
.address_size 64
.visible .entry check(.param .b64 aa, .param .b64 bb, .param .b32 dd, .param .b32 x) {{
.reg .pred pr;
.reg .b64 a,b;
.reg .b32 d,t,c,e;
ld.param.b64 a,[aa]; ld.param.b64 b,[bb]; ld.param.b32 d,[dd]; ld.param.b32 t,[x];
add.u32 c,d,256;add.u32 e,d,320; setp.ne.b32 pr,t,0;
tcgen05.mma.cta_group::{gp}.kind::{op}{suffix} [d], a, b, t{ext}, pr;
ret;
}}
"""
                (p / f"{key}.ptx").write_text(text)
                r = subprocess.run(
                    ["ptxas", "-arch=" + arch, f"{key}.ptx", "-o", f"{key}.cubin"],
                    cwd=p,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                (p / f"{key}.log").write_text(r.stdout)
                token = ""
                if not r.returncode:
                    asm = subprocess.check_output(
                        ["cuobjdump", "-sass", f"{key}.cubin"], cwd=p, text=True
                    )
                    (p / f"{key}.sass").write_text(asm)
                    token = ",".join(re.findall(r"\bUTC\w*MMA[.\w]*", asm))
                w.writerow([arch, gp, op, int(r.returncode == 0), token])
