from pathlib import Path
import sys, subprocess

out = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
s = (here.parent / "nvls8.cu").read_text()
s = (
    s[: s.index("template<int T>")]
    + s[s.index("constexpr int N=8;") : s.index("template<int T> __global__ void pattern")]
)
s = s.replace("int N=8", "int N=MEMBERS").replace("256ull<<20", "16ull<<20")
s += (here / "compare.cu.in").read_text()
p = out / "compare.cu"
p.write_text(s)
for n in sys.argv[2:]:
    exe = "probe" + n
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-O3",
            "-DMEMBERS=" + n,
            "-gencode",
            "arch=compute_103a,code=sm_103a",
            "-lineinfo",
            "compare.cu",
            "-o",
            exe,
            "-lcuda",
        ],
        cwd=out,
        check=True,
    )
    with (out / (exe + ".sass")).open("w") as f:
        subprocess.run(["cuobjdump", "-sass", exe], stdout=f, check=True, cwd=out)
