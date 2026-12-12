"""Process-local alternate FA4 kernel. Do not install or modify the site package."""

import sys, os, pathlib, hashlib, tempfile, importlib.util, importlib.metadata, importlib.abc, subprocess

p = pathlib.Path(
    importlib.metadata.distribution("flash-attn-4").locate_file(
        "flash_attn/cute/flash_fwd_sm100.py"
    )
)
if not p.is_file():
    p = (
        pathlib.Path(importlib.util.find_spec("flash_attn").origin).parent
        / "cute/flash_fwd_sm100.py"
    )
source = p.read_bytes()
old = b"4.0 if const_expr(self.q_dtype.width == 8) else"
new = b"0.0 if const_expr(self.q_dtype.width == 8) else"
assert source.count(old) == 1
altered = source.replace(old, new)
print(
    p,
    "sha256",
    hashlib.sha256(source).hexdigest(),
    "variant",
    hashlib.sha256(altered).hexdigest(),
    flush=True,
)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "stream"))
with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / p.name
    path.write_bytes(altered)

    class Variant(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path_arg, target=None):
            if fullname == "flash_attn.cute.flash_fwd_sm100":
                return importlib.util.spec_from_file_location(fullname, path)

    sys.meta_path.insert(0, Variant())
    import fa

    assert pathlib.Path(sys.modules["flash_attn.cute.flash_fwd_sm100"].__file__) == path
    if len(sys.argv) > 2 and sys.argv[2] == "diag":
        import fa_check
    else:
        with fa.torch.cuda.stream(fa.torch.cuda.Stream()):
            fa.run()
    assert source == p.read_bytes()
    print("unchanged", hashlib.sha256(p.read_bytes()).hexdigest())
