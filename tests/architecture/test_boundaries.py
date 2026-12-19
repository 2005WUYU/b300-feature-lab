"""【建议Review阅读顺序第1/1步】用内存反例和独立安装验证三层边界。
背景：源码扫描与实际导入可能因工作目录、环境变量或预加载模块得出不同结论。
前因：只检查错误数量可能把语法错误或不相关的报错当作成功。
过程：逐条核验违规位置与原因，再只开放允许的目录并启动全新解释器。
后果：无需修改被测包即可检出放宽的规则和隐藏的运行时依赖。
"""
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CHECK = runpy.run_path(str(ROOT / "03_countdown_ablation/check_architecture_boundaries.py"))
OPS = "b300_ops/probe.py"
RUNTIME = "rl_runtime/probe.py"
MODEL = "models/qwen35_35b_a3b/probe.py"
RESTRICTED = (
    ("import sys\nsys.path.insert(0, '/tmp')", "sys.path"),
    ("import sys\nsys.modules['shadow'] = object()", "sys.modules"),
    ("import importlib\nimportlib.import_module('02_whitebox_engine')", "importlib.import_module"),
    ("assert lib.fn(ptr) == 0, 'launch'", "FFI"),
)


def test_python_boundaries() -> None:
    """背景：非法引用可能藏在局部作用域或类型检查分支。
    前因：仅匹配顶层导入会遗漏相对路径和动态加载。
    过程：向真实门禁逐条传入源码字符串，同时检查允许的依赖。
    后果：每条禁令单独失败，语法错误不会冒充依赖违规。
    """
    fixtures = [(OPS, f"import {name}", name) for name in
                ("rl_runtime", "models", "ablation", "prepare_assets", "b300_ep", "numpy")]
    fixtures.extend([
        (RUNTIME, "def f():\n    import models", "models"),
        (RUNTIME, "from ..models import weights", "models"),
        (MODEL, "if TYPE_CHECKING:\n    import prepare_assets", "prepare_assets"),
        (MODEL, "import b300_mesh", "b300_mesh"),
        (MODEL, "import colocate_loop", "colocate_loop"),
        (MODEL, "from models.other import x", "跨模型"),
        (OPS, "from importlib import import_module as im\nim('models')", "importlib.import_module"),
        (RUNTIME, "import sys as s\ns.path.append('/tmp')", "sys.path"),
        (OPS, "native_h = bind_native('x')\nassert native_h.run() == 0, 'rc'", "FFI"),
    ])
    for src in ("EXPERT_OWNERS = {}", "class GatedDeltaNet: pass", "LAYERS = 40",
                "base = '.lab/cache'", "library = 'ep_grad.so'"):
        fixtures.append((RUNTIME, src, "硬编码或路径"))
    for path in (OPS, RUNTIME, MODEL):
        fixtures.extend((path, src, reason) for src, reason in RESTRICTED)
    for path, src, reason in fixtures:
        issues = CHECK["check_python_source"](path, src)
        location = f"{path}:{len(src.splitlines())} "
        assert any(s.startswith(location) and reason in s for s in issues), (path, src, issues)
    # 数字开头的模块名不能写进Python静态导入语法，单独核验解析后的目标和上面的动态导入。
    target = "02_whitebox_engine.b300_rl"
    reason = CHECK["_check_import_target"]("model", MODEL, target)
    assert reason and target in reason and "编号" in reason, "numeric legacy package accepted"
    for path, src in ((OPS, "from . import libraries"), (RUNTIME, "import b300_ops"),
                      (MODEL, "from rl_runtime import ModelSpec"), (OPS, "rc = lib.fn(ptr)\nassert rc == 0, 'rc'")):
        issues = CHECK["check_python_source"](path, src)
        assert not issues, issues
    print(f"Python negative cases passed = {len(fixtures) + 1}", flush=True)


def test_cuda_boundaries() -> None:
    """背景：合法的引号包含也可能指向包外。
    前因：仅检查字面路径无法识别软链穿透。
    过程：在临时目录准备合法头、越界软链和缺失头三类输入。
    后果：正常包含必须通过，三种越界行为必须报告正确行号。
    """
    path = "b300_ops/probe.cu"
    with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
        root = Path(tmp)
        include = root / "b300_ops/include"
        include.mkdir(parents=True)
        (include / "ok.cuh").touch()
        (root / "models").mkdir()
        outside = root / "models/model.cuh"
        outside.touch()
        (include / "alias.cuh").symlink_to(outside)
        positive = '#include "ok.cuh"\n'
        valid = CHECK["check_cuda_source"](path, positive, root)
        assert not valid, valid
        for header, cause in (("../models/model.cuh", "穿透"), ("ep_tiles_v9.cuh", "无法"),
                              ("alias.cuh", "越出")):
            issues = CHECK["check_cuda_source"](path, positive + f'#include "{header}"', root)
            assert len(issues) == 1 and issues[0].startswith(f"{path}:2 ") and cause in issues[0], issues
        angle = CHECK["check_cuda_source"](path, positive + "#include <../models/model.cuh>\n", root)
        assert len(angle) == 1 and angle[0].startswith(f"{path}:2 ") and "穿透" in angle[0], angle
    print("CUDA negative cases passed = 4", flush=True)


def test_no_legacy_mutation() -> None:
    """背景：旧兼容层可能通过猴子补丁修改规范运行时数据类。
    前因：全局改写PackedBatch会影响后续所有模型无关消费者。
    过程：在独立子进程先记录PackedBatch字段与属性，再导入b300_packed后逐项对比。
    后果：规范数据类构造器、字段与属性在导入旧层前后完全一致。
    """
    code = """
import dataclasses, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/02_whitebox_engine']
import rl_runtime
cls = rl_runtime.PackedBatch
before_init = cls.__init__
before_keys = set(vars(cls))
before_fields = tuple(f.name for f in dataclasses.fields(cls))
import b300_packed
assert cls.__init__ is before_init, 'PackedBatch.__init__ mutated by legacy import'
assert set(vars(cls)) == before_keys, f'PackedBatch attrs mutated: {set(vars(cls)) ^ before_keys}'
assert tuple(f.name for f in dataclasses.fields(cls)) == before_fields, 'PackedBatch fields mutated'
assert not hasattr(cls, 'prefill') and not hasattr(cls, 'attention'), 'Qwen hooks leaked onto rl_runtime.PackedBatch'
assert b300_packed.PackedBatch is not cls, 'legacy PackedBatch must not alias canonical PackedBatch'
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)], check=True)
    print("Legacy immutability regression passed", flush=True)


PROBE = """
import importlib.util
import pathlib
import sys
room = pathlib.Path.cwd()
repo = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(room))
assert repo not in map(pathlib.Path, sys.path), sys.path
for name in sys.argv[2:]:
    assert importlib.util.find_spec(name) is None, name
for path in sys.path:
    assert not pathlib.Path(path).name.startswith(('01_', '02_', '03_')), path
"""
AUDIT = """
for name in sys.modules:
    top = name.partition('.')[0]
    assert top not in sys.argv[2:], name
    assert top == 'b300_ops' or not top.startswith('b300_'), name
    assert not top.startswith(('01_', '02_', '03_')), name
"""
TOY = """
import torch
from tests.rl_runtime.toy_moe_model import build_bundle
torch.set_num_threads(2)
torch.manual_seed(17)
bundle = build_bundle()
with torch.no_grad():
    backend = bundle.rollout
    cache = backend.allocate(2, 8)
    before = cache.pointers()
    prompts = [torch.tensor([3, 4]), torch.tensor([5, 6, 7])]
    hidden = backend.prefill(prompts, torch.arange(2), cache)
    assert hidden.shape == (2, 512), hidden.shape
    ids, logp = backend.sample(hidden, True, 1.0)
    assert torch.isfinite(logp).all(), logp
    actual = backend.decode(ids, torch.tensor([2, 3]), None, cache.rows(0, 2))
    complete = [torch.tensor([*p.tolist(), int(i)]) for p, i in zip(prompts, ids, strict=True)]
    expected = backend.prefill(complete, torch.arange(2), backend.allocate(2, 8))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert before == cache.pointers(), 'cache storage changed'
"""


def test_isolation() -> None:
    """背景：当前仓库根同时提供三个包，常规导入无法证明隔离。
    前因：继承搜索路径或缓存的模块会掩盖反向依赖。
    过程：隔离解释器只加入临时安装根，分别导入算子、运行时并执行真实缓存解码。
    后果：缺失的上层包不能被解析，执行后也不能出现旧扁平模块。
    """
    ops = """
from b300_ops import attention, build, comm, grpo_head, libraries, mxfp8_moe, optim, routing
from b300_ops.comm import train_ar
"""
    runtime = """
from rl_runtime import packing, planning, rolling, rollout, shrinking, state, training
"""
    cases = [
        (["b300_ops"], ["models", "rl_runtime"], ops),
        (["b300_ops", "rl_runtime"], ["models"], runtime),
        (["b300_ops", "rl_runtime", "tests"], ["models"], TOY),
    ]
    legacy = ["01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation"]
    for allowed, excluded, program in cases:
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            for name in allowed:
                if name == "tests":
                    (Path(tmp) / name).mkdir()
                    for member in ("__init__.py", "rl_runtime"):
                        (Path(tmp) / name / member).symlink_to(ROOT / name / member)
                else:
                    (Path(tmp) / name).symlink_to(ROOT / name, target_is_directory=True)
            command = [sys.executable, "-I", "-B", "-c", PROBE + program + "\n" + AUDIT, str(ROOT), *excluded, *legacy]
            subprocess.run(command, cwd=tmp, check=True)
        print(f"Isolated import passed = {allowed}", flush=True)


if __name__ == "__main__":
    test_python_boundaries()
    test_cuda_boundaries()
    test_isolation()
    test_no_legacy_mutation()
