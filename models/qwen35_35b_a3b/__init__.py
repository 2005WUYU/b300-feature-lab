"""【建议Review阅读顺序第1/17步】Qwen3.5-35B-A3B文本模型的规格、复制域和动态库入口。
背景：两个数据副本各用四卡切分词表、注意力与路由专家。
前因：参数字节顺序与专家广播顺序分别影响断点恢复和跨卡通信。
过程：固定分片尺寸与层序归属，按显式目录或环境变量延迟解析模型动态库。
后果：导入模型时既不分配显存，也不建立通信组。
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes as ct
from datetime import timedelta
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from b300_ops.libraries import LIBRARY_NAMES, KernelLibraries, search_dirs
from rl_runtime import ModelSpec, Topology

TP = 4
WORLD = 8
PREFIX = "model.language_model."
HEAD = "lm_head.weight"
SHARD_BYTES = 17_372_518_816
EXPERT_OWNERS = {f"layers.{layer}.mlp.experts.{proj}": layer % 2
                 for layer in range(40) for proj in ("gate_up_proj", "down_proj")}
QWEN35_SPEC = ModelSpec(
    hidden_size=2048, vocab_size=248320, device=torch.device("cuda"), dtype=torch.bfloat16,
    max_context=8192, max_train_rows=16384, max_prefill_rows=16384, max_decode_rows=512,
)
Weights = dict[str, torch.Tensor]
Cache = dict[str, tuple[torch.Tensor, torch.Tensor]]


def create_topology() -> Topology:
    """背景：同址八卡分成两个TP4副本，副本内相邻两卡共享KV头。
    前因：任意进程若省略非本组的创建就会打乱全局通信序。
    过程：按TP、KV和DP次序在所有进程创建同一组列表。
    后果：各卡只保留所属三个子组及原始世界组。
    """
    assert dist.get_world_size() == WORLD, "同机双副本需要八个进程"
    rank = dist.get_rank()
    timeout = timedelta(minutes=10)
    tp = [dist.new_group(list(range(i, i + TP)), timeout=timeout) for i in (0, TP)]
    kv = [dist.new_group([i, i + 1], timeout=timeout) for i in range(0, WORLD, 2)]
    dp = [dist.new_group([i, i + TP], timeout=timeout) for i in range(TP)]
    return Topology(tp[rank // TP], kv[rank // 2], dp[rank % TP], dist.group.WORLD)


def native_path(name: str, qwen_lib_dir: Path | None = None) -> Path:
    """背景：模型与通用库可分开部署。前因：导入时固化路径会忽略进程后续配置。
    过程：按显式目录、B300_KERNEL_DIR与包内目录查找。
    后果：返回可复用的绝对路径，缺失时列出检查过的位置。
    """
    dirs = (*search_dirs(qwen_lib_dir), Path(__file__).resolve().parent / "lib")
    for folder in dirs:
        path = folder / f"{name}.so"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"未找到{name}.so，已检查{dirs}")


@contextmanager
def operator_dir(libraries: KernelLibraries, keys: tuple[str, ...]) -> Iterator[Path | None]:
    """背景：部分通用算子的构造函数只接受一个目录。前因：部署时可能逐库指定文件或分开安装配对库。
    过程：常规安装直接复用目录，分散或自定义文件名仅在绑定期间建立临时规范名。
    后果：加载器按真实绝对路径缓存句柄，无需更改全局查找路径或保留临时目录。
    """
    if all(vars(libraries)[key] is None for key in keys):
        yield libraries.lib_dir
        return
    paths = {LIBRARY_NAMES[key][0]: libraries.path_for(key) for key in keys}
    folder = next(iter(paths.values())).parent
    if all((folder / name).resolve() == path for name, path in paths.items()):
        yield folder
        return
    with TemporaryDirectory(prefix="qwen-kernels-") as tmp:
        for name, path in paths.items():
            (Path(tmp) / name).symlink_to(path)
        yield Path(tmp)


@cache
def _handle(path: Path) -> ct.CDLL:
    """背景：合并库含多组入口。前因：分别打开会得到不同的函数对象。
    过程：按解析后的文件路径缓存句柄。后果：各组入口共享同一份原生库。
    """
    return ct.CDLL(str(path))


@cache
def bind_native(path: Path, configure: Callable[[ct.CDLL], None]) -> ct.CDLL:
    """背景：相同库可能由训练和采样分别使用。前因：重复配置签名会改变共享函数对象。
    过程：按绝对路径和签名配置函数缓存绑定。后果：只在首次使用对应接口时初始化。
    """
    lib = _handle(path)
    configure(lib)
    return lib


from .backends import build_qwen_bundle

__all__ = [
    "EXPERT_OWNERS", "HEAD", "PREFIX", "QWEN35_SPEC", "SHARD_BYTES", "TP", "WORLD",
    "build_qwen_bundle", "create_topology",
]
