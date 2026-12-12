"""Build a long-run, checked variant of the old ultra_fp4 kernel. Only source-level substitutions below."""

import pathlib, sys, subprocess

dest = pathlib.Path(sys.argv[1]).resolve()
here = pathlib.Path(__file__).resolve().parent
src = (
    (here.parents[1] / "ultra_fp4.cu").read_text().split("template<int K, int N, int Group = 1>")[0]
)


def replace(p, q):
    global src
    assert src.count(p) == 1, p
    src = src.replace(p, q)


replace(
    "int iters, Result* out",
    "int iters, Result* out,unsigned salt,int mixed,int mode,float* reference",
)
replace(
    "const unsigned t = threadIdx.x;",
    """const unsigned t = threadIdx.x;
    auto word=[&](unsigned idx,unsigned seed){
      unsigned x=(idx^seed)*0x45d9f3bu;
      x=(x^(x>>16))*0x9e3779b9u;x^=x>>16;
      return 0x22222222u | (mixed?(x&0x88888888u):0u);
    };""",
)
replace("a[j] = 0x22222222u;", "a[j]=word(j,salt+blockIdx.x*17);")
replace("b[j] = 0x22222222u;", "b[j]=word(j,salt+blockIdx.x*17+1907u);")
replace("if constexpr (!Verify) {", "if (iters>0) {")
replace("if constexpr (Verify) {", "if (mode!=0) {")
replace(
    "for (int j=0; j<4; ++j) bad += __uint_as_float(v[j]) != float(K);",
    """for (int j=0; j<4; ++j){
                size_t slot=(size_t(blockIdx.x)*128+t)*N+col+j;
                float result=__uint_as_float(v[j]);
                if(mode==1){
                    reference[slot]=result;
                    bad+= !isfinite(result) || fabsf(result)>K || (!mixed && result!=float(K));
                }else bad+=result!=reference[slot]*float(iters*32+1);
            }""",
)
src += (here / "long_main.txt").read_text()
(dest / "long.cu").write_text(src)
subprocess.run(
    [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-lineinfo",
        "-I" + str(here.parents[2] / "include"),
        "-gencode",
        "arch=compute_103a,code=sm_103a",
        "-l:libnvidia-ml.so.1",
        str(dest / "long.cu"),
        "-o",
        str(dest / "long"),
    ],
    check=True,
)
with open(dest / "long.sass", "w") as f:
    subprocess.run(["cuobjdump", "-sass", str(dest / "long")], stdout=f, check=True)
