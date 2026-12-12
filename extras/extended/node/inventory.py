import pathlib, subprocess, importlib.metadata as m, sys, collections, re, concurrent.futures, csv, ctypes as c, json

D = pathlib.Path(sys.argv[1])
l = c.CDLL("libcuda.so.1")
assert l.cuInit(0) == 0
dev = []
for i in range(8):
    d = dict(index=i)
    for a, name in [
        (136, "decompression_mask"),
        (137, "max_decompressed_B"),
        (16, "SMs"),
        (134, "reserved_attr134"),
    ][:3]:
        x = c.c_int()
        assert l.cuDeviceGetAttribute(c.byref(x), a, i) == 0
        d[name] = x.value
    dev.append(d)
(D / "env/devices.json").write_text(json.dumps(dev, indent=2))
(D / "env/python_libraries.txt").write_text(
    "\n".join(sorted(f"{d.metadata['Name']} {d.version}" for d in m.distributions()))
)
import sysconfig

p = pathlib.Path(sysconfig.get_path("purelib"))
files = set()
for pat in [
    "*deep*/*.so*",
    "*deep*.so*",
    "*sgl*/*.so*",
    "*flash*.so*",
    "*flash*/*.so*",
    "nvidia/*/lib/*.so*",
    "nvidia/cu13/lib/*.so*",
    "torch/lib/*cuda*.so*",
    "*transformer*.so*",
    "*transformer*/*.so*",
    "*mooncake*/*.so*",
    "*triton*/*.so*",
    "*tokenspeed*/*.so*",
    "*cutlass*/*/*.so*",
]:
    files |= {k.resolve() for k in p.glob(pat) if k.is_file()}
for pat in [
    "/usr/local/cuda/lib64/libcublas*.so*",
    "/usr/local/cuda/lib64/libcu*solver*.so*",
    "/usr/local/cuda/lib64/libcusparse*.so*",
]:
    import glob

    files |= {pathlib.Path(k).resolve() for k in glob.glob(pat)}


def run(f):
    try:
        r = subprocess.run(
            ["cuobjdump", "--list-elf", str(f)], capture_output=True, text=True, timeout=90
        )
        tags = collections.Counter(re.findall(r"\bsm_(\d+[af]?)\.", r.stdout))
        return [
            str(f),
            f.stat().st_size,
            r.returncode,
            len(r.stdout.splitlines()),
            sum(tags.values()),
            tags["103a"],
            tags["103"],
            json.dumps(tags),
            r.stderr[:120].strip(),
        ]
    except Exception as e:
        return [str(f), f.stat().st_size, -1, 0, 0, 0, 0, "{}", str(e)]


with concurrent.futures.ThreadPoolExecutor(3) as pool, (D / "env/elf.csv").open("w") as fp:
    w = csv.writer(fp)
    w.writerow(
        ["file", "bytes", "exit", "elf_lines", "tagged", "103a", "103", "targets", "warning"]
    )
    w.writerows(pool.map(run, sorted(files)))
