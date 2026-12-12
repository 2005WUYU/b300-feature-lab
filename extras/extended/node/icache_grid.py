"""Build all-SM variant of the original verified hot loop. Sentinels guard against upstream source drift."""

import pathlib, sys, subprocess, os

root = pathlib.Path(__file__).resolve().parents[2]
out = pathlib.Path(sys.argv[1]).resolve()
out.mkdir()
build = (
    (root / "icache.py")
    .read_text()
    .replace(
        "mul.wide.u32 off,lane,48;",
        """mov.u32 tid,%ctaid.x;
   mad.lo.u32 tid,tid,256,lane;
   mul.wide.u32 off,tid,48;""",
    )
)
assert "mad.lo.u32 tid" in build
(out / "grid.py").write_text(build)
s = (root / "icache_run.cpp").read_text().replace("max_threads = 256;", "max_threads = 256*148;")
s = s.replace(
    "shapes.push_back(s);",
    "CK(cuFuncSetAttribute(s.kernel,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,131072));shapes.push_back(s);",
)
s = (
    s.replace("524288u", "131072u")
    .replace("s.kernel,1,1,1,32*warps,1,1,0", "s.kernel,148,1,1,32*warps,1,1,131072")
    .replace("Result host[max_threads];", "static Result host[max_threads];")
    .replace("out,32*warps*sizeof", "out,max_threads*sizeof")
)
s = (
    s.replace(
        "for(int w=0; w<warps; ++w){",
        """bool seen[256]={};
            for(int block=0;block<148;block++){
              int off=block*256;
              auto sm=host[off].sm;
              if(sm>=256||seen[sm])return 7;
              seen[sm]=true;
              for(int w=0; w<warps; ++w){""",
    )
    .replace("host[32*w]", "host[off+32*w]")
    .replace("host[i]", "host[off+i]")
    .replace("return 5; }", "return 5; }}")
)
assert "s.kernel,148" in s and "host[off+i]" in s
(out / "grid.cpp").write_text(s)
os.chdir(out)
subprocess.run(
    [
        "python3",
        "grid.py",
        *map(
            str,
            (
                8,
                16,
                24,
                28,
                30,
                31,
                32,
                33,
                34,
                36,
                40,
                48,
                64,
                80,
                96,
                112,
                120,
                124,
                126,
                128,
                130,
                132,
                136,
                144,
                160,
                192,
                224,
                256,
            ),
        ),
    ],
    check=True,
)
subprocess.run(
    ["g++", "-I/usr/local/cuda/include", "-O3", "-std=c++17", "grid.cpp", "-lcuda", "-o", "grid"],
    check=True,
)
with open("raw.csv", "w") as f:
    subprocess.run(["./grid", sys.argv[2]], stdout=f, check=True)
