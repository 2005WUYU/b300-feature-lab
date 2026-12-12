from pathlib import Path
import subprocess, sys

# Compilation only, no kernel launch. Every trial has a separate input and log.
root = Path(sys.argv[1]) / "forms"
root.mkdir(exist_ok=True)
forms = {
    "ld4t": "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8x16.b4x16_p64 {%0,%1}, [%2];",
    "ld6t": "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8x16.b6x16_p32 {%0,%1}, [%2];",
    "st4t": "stmatrix.sync.aligned.m16n8.x1.trans.shared.b4x16_p64.b8x16 [%2], {%0};",
    "st16t": "stmatrix.sync.aligned.m16n16.x1.trans.shared.b8 [%2], {%0,%1};",
    "cp_multi": "tcgen05.cp.cta_group::2.32x128b.warpx4.multicast::cluster [%2], %3;",
    "redux": "redux.sync.max.abs.f32 %4,%5,0xffffffff;",
    "redux_nan": "redux.sync.max.abs.NaN.f32 %4,%5,0xffffffff;",
    "redux_nan_first": "redux.sync.max.NaN.abs.f32 %4,%5,0xffffffff;",
    "ue8m0": "cvt.rp.satfinite.ue8m0x2.f32 %6,%5,%5;",
    "e3m2": "cvt.rn.satfinite.e3m2x2.f32 %6,%5,%5;",
    "e2m3": "cvt.rn.satfinite.e2m3x2.f32 %6,%5,%5;",
}
for name, code in forms.items():
    p = root / (name + ".cu")
    p.write_text(
        '''__global__ void probe(int *out,int addr,long long desc,float v) {
    int a=0,b=0; float f=v; unsigned short r=0;
    asm volatile("'''
        + code
        + """" : "+r"(a),"+r"(b),"+r"(addr),"+l"(desc),"+f"(f),"+f"(v),"+h"(r)::"memory");
    out[threadIdx.x]=a+b+r+__float_as_int(f);
}
"""
    )
    with (root / (name + ".log")).open("w") as f:
        c = subprocess.run(
            [
                "nvcc",
                "-O3",
                "-std=c++17",
                "-gencode",
                "arch=compute_103a,code=sm_103a",
                "-c",
                str(p),
                "-o",
                str(root / (name + ".o")),
            ],
            stdout=f,
            stderr=f,
        ).returncode
    print(name, c, flush=True)
