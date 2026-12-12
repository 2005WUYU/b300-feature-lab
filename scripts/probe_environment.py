"""Report CUDA multicast attributes and optional Python libraries without loading model weights."""
import ctypes as ct
from importlib import metadata, util
from pathlib import Path

MULTICAST_SUPPORTED = 132
MODULES = ("torch", "cutlass", "flashinfer", "deep_ep", "triton", "transformer_engine")
SOURCE_HINTS = ("sm103", "mxf4", "blockscaled", "fmha", "clc", "tcgen05")


def show_devices():
    cuda = ct.CDLL("libcuda.so.1")
    count = ct.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)):
        raise SystemExit("Cannot enumerate visible CUDA devices")
    for gpu in range(count.value):
        value = ct.c_int()
        result = cuda.cuDeviceGetAttribute(ct.byref(value), MULTICAST_SUPPORTED, gpu)
        status = str(bool(value.value)) if result == 0 else f"unknown (CUDA status {result})"
        print(f"CUDA {gpu}  multicast={status}")


def show_modules():
    packages = metadata.packages_distributions()
    for name in MODULES:
        spec = util.find_spec(name)
        if spec is None:
            print(f"{name}  missing")
            continue
        versions = [f"{dist} {metadata.version(dist)}" for dist in packages.get(name, [])]
        print(f"{name}  {', '.join(versions)}  {spec.origin or 'namespace package'}")
        if name == "cutlass":
            matches = [
                path
                for directory in spec.submodule_search_locations or []
                for path in Path(directory).rglob("*")
                if path.is_file() and any(key in path.name.lower() for key in SOURCE_HINTS)
            ]
            print(f"{len(matches)} matching CUTLASS files, showing up to 25")
            for path in sorted(matches)[:25]:
                print(f"  {path}")


if __name__ == "__main__":
    show_devices()
    show_modules()
