"""【建议Review阅读顺序第2/3步】集中解析与缓存B300通用算子的原生动态库句柄。
背景：独立算子库需在无模型目录和无实验脚本目录的干净环境下定位七个原生动态库。
前因：旧代码通过硬编码父目录拼接缓存路径或依赖prepare_assets，搬移目录即失效。
过程：按显式目录、环境变量B300_KERNEL_DIR与包内lib顺序解析路径，并按绝对路径与ABI缓存句柄。
后果：同一进程内仅配置一次ctypes签名，且零依赖任何上层模型或实验路径。
"""
from __future__ import annotations

from collections.abc import Callable
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PACKAGED_LIB_DIR = PACKAGE_ROOT / "lib"

LIBRARY_NAMES: dict[str, tuple[str, ...]] = {
    "ordered_merge": ("b300_ordered_merge.so",),
    "moe_mxfp8": ("b300_moe_mxfp8.so", "moe_mxfp8_cuda.so"),
    "grpo_head": ("b300_grpo_head.so", "grpo_head.so"),
    "optim": ("b300_optim.so", "optim_b300.so"),
    "multimem": ("b300_multimem.so", "multimem_fast.so", "multimem.so"),
    "train_ar": ("b300_train_ar.so", "train_allreduce.so"),
    "attention": ("b300_attention.so", "attention.so"),
}

_HANDLE_CACHE: dict[tuple[str, str], ct.CDLL] = {}


@dataclass(frozen=True)
class KernelLibraries:
    """显式绑定的七个通用动态库路径配置，缺省项按标准查找顺序解析。"""
    lib_dir: Path | None = None
    ordered_merge: Path | None = None
    moe_mxfp8: Path | None = None
    grpo_head: Path | None = None
    optim: Path | None = None
    multimem: Path | None = None
    train_ar: Path | None = None
    attention: Path | None = None

    def path_for(self, key: str) -> Path:
        """背景：调用方可能只覆盖单个库路径或统一指定产物目录。
        前因：散落的路径判断会造成同一进程混用新旧两套二进制。
        过程：优先返回对应字段覆盖路径，否则按目录与环境变量回退查找。
        后果：返回已解析的绝对路径，缺库时抛出明确文件缺失异常。
        """
        overrides = {
            "ordered_merge": self.ordered_merge,
            "moe_mxfp8": self.moe_mxfp8,
            "grpo_head": self.grpo_head,
            "optim": self.optim,
            "multimem": self.multimem,
            "train_ar": self.train_ar,
            "attention": self.attention,
        }
        assert key in overrides, f"未知原生库标识{key}"
        return resolve_library(key, explicit=overrides[key], lib_dir=self.lib_dir)


def search_dirs(lib_dir: Path | None = None) -> tuple[Path, ...]:
    """背景：算子库既可能以独立wheel安装，也可能指向外部编译产物目录。
    前因：禁止通过硬编码实验缓存目录来定位动态库。
    过程：依次收集显式目录、B300_KERNEL_DIR与包内lib目录并去重。
    后果：返回确定顺序的查找目录元组。
    """
    dirs: list[Path] = []
    if lib_dir is not None:
        dirs.append(Path(lib_dir).expanduser())
    env_dir = os.environ.get("B300_KERNEL_DIR")
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.append(PACKAGED_LIB_DIR)
    unique: list[Path] = []
    for item in dirs:
        resolved = item.resolve()
        if resolved not in unique:
            unique.append(resolved)
    return tuple(unique)


def resolve_library(
    key: str,
    explicit: Path | None = None,
    lib_dir: Path | None = None,
) -> Path:
    """背景：七个通用库各有规范文件名及兼容别名。
    前因：未找到二进制时直接调用CDLL报错信息不利于排查环境配置。
    过程：先校验显式文件路径，再按优先级扫描查找目录中的候选文件名。
    后果：命中即返回绝对路径，否则列出全部候选路径并报错。
    """
    assert key in LIBRARY_NAMES, f"未登记的原生库名称{key}"
    if explicit is not None:
        target = Path(explicit).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"显式指定的原生库不存在:{target}")
        return target
    checked: list[str] = []
    for folder in search_dirs(lib_dir):
        for name in LIBRARY_NAMES[key]:
            candidate = folder / name
            checked.append(str(candidate))
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"未找到通用原生库{key},已检查:{','.join(checked)}")


def load_library(
    key: str,
    abi_tag: str,
    configure: Callable[[ct.CDLL], None],
    explicit: Path | None = None,
    lib_dir: Path | None = None,
) -> ct.CDLL:
    """背景：ctypes重复声明argtypes虽幂等，但混用不同ABI标签易隐藏符号缺失。
    前因：各算子模块需要进程级单例句柄避免重复加载动态库。
    过程：按解析后的绝对路径与ABI标签查表，未命中时加载并执行签名绑定回调。
    后果：返回已配置完整指针与返回类型的共享库句柄。
    """
    path = resolve_library(key, explicit=explicit, lib_dir=lib_dir)
    cache_key = (str(path), abi_tag)
    handle = _HANDLE_CACHE.get(cache_key)
    if handle is None:
        handle = ct.CDLL(str(path))
        configure(handle)
        _HANDLE_CACHE[cache_key] = handle
    return handle


def clear_cache() -> None:
    """背景：架构隔离测试可能在同一进程内切换不同产物目录验证句柄解析。
    前因：保留旧缓存条目会掩盖重新绑定逻辑的缺陷。
    过程：清空进程级原生库句柄映射。
    后果：后续调用将按当前配置重新解析并配置签名。
    """
    _HANDLE_CACHE.clear()
