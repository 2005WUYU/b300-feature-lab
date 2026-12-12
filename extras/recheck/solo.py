from pathlib import Path
import sys

s = Path(sys.argv[1] + "/compare.cu").read_text()
k = s.index(" int i=threadIdx.x;")
end = s.index(' asm volatile("fence.proxy.alias;"', k)
s = s[:k] + """int j=blockIdx.x+513;
#define DO(OP,S) { unsigned a;asm volatile("multimem.ld_reduce.relaxed.sys.global.add." OP S " %0,[%1];":"=r"(a):"l"(in+j):"memory");out[j]=a;}
""" + s[end:]
s = s.replace("<<<1,128>>>", "<<<1,1>>>")
Path(sys.argv[1] + "/solo/solo.cu").write_text(s)
