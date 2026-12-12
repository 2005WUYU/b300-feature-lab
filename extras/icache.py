"""Build an unrolled FFMA footprint sweep and verify final sm_103a hot-loop bytes."""
import concurrent.futures as cf
import csv
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent
# Geometric coverage plus intermediate samples close to possible transitions.
sizes_kib = [2, 3, 4, 6, 8, 10, 12, 14, 15, 16, 17, 18, 20, 22, 24, 28, 30, 32, 34, 36,
             40, 44, 48, 52, 56, 60, 62, 64, 66, 68, 72, 80, 88, 96, 104, 112, 120, 124,
             128, 132, 136, 144, 160, 176, 192, 208, 224, 240, 248, 256]
chains = 8

def generate(n):
    # Assembly emitted directly so the frontend cannot silently reroll long bodies.
    s = """.version 8.8
.target sm_103a
.address_size 64
.visible .entry icache(
   .param .u64 output_ptr, .param .u32 rounds, .param .f32 a, .param .f32 b
){
   .reg .f32 x<8>, alpha, beta;
   .reg .b64 clk0, clk1, elapsed, out, off;
   .reg .b32 lane, tid, it, rem, sm, c;
   .reg .pred start, again;
   ld.param.u64 out,[output_ptr];
   ld.param.u32 rem,[rounds];
   ld.param.f32 alpha,[a];
   ld.param.f32 beta,[b];
   mov.u32 lane,%tid.x;
   mov.u32 it,0;
   mov.u32 sm,%smid;
   mul.wide.u32 off,lane,48;
   add.u64 out,out,off;
   mov.u64 clk0,0;
"""
    for i in range(chains):
        s += f"   add.u32 c,lane,{i+1}; cvt.rn.f32.u32 x{i},c;\n"
    s += """BODY:
   .pragma "nounroll";
   setp.eq.u32 start,it,4;
   @start mov.u64 clk0,%clock64;
"""
    group = "".join(f"   fma.rn.f32 x{i},x{i},alpha,beta;\n" for i in range(chains))
    s += group*(n//chains)
    s += """   add.u32 it,it,1;
   setp.lt.u32 again,it,rem;
   @again bra.uni BODY;
   mov.u64 clk1,%clock64;
   sub.u64 elapsed,clk1,clk0;
   st.global.u64 [out],elapsed;
   st.global.u32 [out+8],sm;
"""
    for i in range(chains):
        s += f"   st.global.f32 [out+{16+4*i}],x{i};\n"
    return s+"   ret;\n}\n"

def build(kib):
    n = kib*64
    base = root/f"hot_{kib:03d}"
    ptx = base.with_suffix(".ptx")
    cubin = base.with_suffix(".cubin")
    ptx.write_text(generate(n))
    with base.with_suffix(".ptxas.log").open("w") as log:
        subprocess.run(["ptxas", "-arch=sm_103a", "-O3", "-v",str(ptx),"-o",str(cubin)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    sass = subprocess.check_output(["cuobjdump","-sass",str(cubin)],text=True)
    base.with_suffix(".sass").write_text(sass)
    instructions = []
    loops = []
    for m in re.finditer(r"/\*([0-9a-f]+)\*/\s+([^\n;]+);",sass):
        pc = int(m[1],16)
        op = m[2].strip()
        instructions.append((pc,op))
        branch = re.search(r"\bBRA(?:\.\w+)*\s+.*?0x([0-9a-f]+)",op)
        if branch and int(branch[1],16) < pc:
            loops.append((int(branch[1],16),pc))
    if len(loops) != 1: raise ValueError((kib,loops))
    lo,hi = loops[0]
    body = [op for pc,op in instructions if lo<=pc<=hi]
    actual = sum(bool(re.search(r"\bFFMA\b",op)) for op in body)
    if actual != n or (hi+16-lo)!=16*len(body): raise ValueError((kib,lo,hi,actual,len(body)))
    assert not any(re.search(r"\b(LDG|STG|LDL|STL|LDS|STS|CALL)\b",op) for op in body)
    assert any('SR_CLOCKLO' in op for op in body)
    assert any('SR_CLOCKLO' in op for pc,op in instructions if pc>hi)
    return (kib,n,hex(lo),hex(hi),hi+16-lo,len(body),actual,len(body)-actual)

if __name__ == "__main__":
    selected = [int(k) for k in sys.argv[1:]] or sizes_kib
    with cf.ThreadPoolExecutor(max_workers=10) as pool:
        stats = list(pool.map(build,selected))
    with (root/"loop_bytes.csv").open("w") as fh:
        w = csv.writer(fh)
        w.writerow(["nominal_kib","planned_ffma","begin","backedge","hot_bytes","instructions","ffma","other"])
        w.writerows(stats)
    print("Verified",len(stats),"loop bodies")
