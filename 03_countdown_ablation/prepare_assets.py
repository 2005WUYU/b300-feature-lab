"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：3套权重合计约153GB，单个分片超过5GB。
前因：写入60GB系统盘或把中断的分片当完整权重会使后续加载失败。
过程：只读查找/infra，缺失才允许显式下载至独立数据盘，分段续传并核对固定提交的摘要。
后果：终端输出可交给白盒加载器的路径，共享目录不建锁、不补文件、不写缓存。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time

import requests
from safetensors import SafetensorError, safe_open
from urllib3.exceptions import HTTPError

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / ".lab"
INFRA = Path("/infra")
GIB = 1 << 30
RESERVE = 64 * GIB
BLOCK = 16 << 20
WORKERS = 8
REVISIONS = {
    "Qwen/Qwen3.5-4B-Base": "1001bb4d826a52d1f399e183466143f4da7b741b",
    "Qwen/Qwen3.5-35B-A3B-Base": "0f0813072d2358973511097385626f21fcb6d422",
    "Qwen/Qwen3.6-35B-A3B": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
    "Jiayi-Pan/Countdown-Tasks-3to4": "408f70d177020686d34a56bba5952feb45aaaee4",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
}
DATA = {
    "Jiayi-Pan/Countdown-Tasks-3to4": {"data/train-00000-of-00001.parquet"},
    "openai/gsm8k": {"main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet"},
}


def complete(folder: Path, repo: str) -> bool:
    """背景：4B有2个分片，35B的两个版本各有14和26个分片。
    前因：目录存在不代表索引中的所有分片都已就绪。
    过程：核对数据集文件或模型配置、分词器及索引引用的每个权重头。
    后果：残缺目录不会作为已完成的输入返回，此检查不替代下载摘要校验。
    """
    try:
        if repo in DATA:
            return all((folder / name).stat().st_size > 0 for name in DATA[repo])
        if not (folder / "tokenizer.json").is_file():
            return False
        config = json.loads((folder / "config.json").read_text())["text_config"]
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        expected = (2560, 32) if repo == "Qwen/Qwen3.5-4B-Base" else (2048, 40)
        if (config["hidden_size"], config["num_hidden_layers"]) != expected or not index:
            return False
        for name in set(index.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                return False
            with safe_open(folder / name, framework="numpy") as weights:
                if set(weights.keys()) != {key for key, shard in index.items() if shard == name}:
                    return False
        return True
    except (OSError, KeyError, ValueError, TypeError, SafetensorError):
        return False


def check_storage(path: Path, required: int) -> None:
    """背景：4B需约9.34GB，系统盘可能只有60GB。
    前因：当前目录可写无法证明分片落到独立数据盘。
    过程：拒绝路径跳转、系统盘和跨设备子目录，另保留64GiB可用空间。
    后果：剩余容量不足时在写文件前终止，不回落到用户目录或/tmp。
    """
    if not path.is_relative_to(LAB) or ".." in path.parts or path.resolve() != path:
        raise ValueError(f"写入路径必须位于本仓库.lab且不能经软链接跳转，收到{path}")
    if path.is_file() and path.stat().st_nlink != 1:
        raise ValueError(f"拒绝向含共享硬链接的文件写入，收到{path}")
    parent = path
    while not parent.exists():
        parent = parent.parent
    device = parent.stat().st_dev
    if device == Path("/").stat().st_dev or device != ROOT.stat().st_dev:
        raise OSError(f"{parent}不在仓库独立数据盘，拒绝写入")
    free = shutil.disk_usage(parent).free
    if free < required + RESERVE:
        raise OSError(f"可用{free/GIB:.1f}GiB，下载还需{required/GIB:.1f}GiB且预留64GiB")


def read_range(url: str, start: int, end: int, size: int) -> bytes:
    """背景：16MiB一段，最后一段可能不足16MiB。
    前因：部分服务会忽略Range并返回整个5GB文件。
    过程：先核对状态码和Content-Range，再读取最多一段并检查长度。
    后果：网络中断可重试，偏移不符的数据不会进入权重文件。
    """
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as reply:
                reply.raise_for_status()
                full = start == 0 and end + 1 == size and reply.status_code == 200
                if not full and reply.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError(f"服务未返回请求的字节范围{start}..{end}")
                block = reply.raw.read(end - start + 2)
                if len(block) != end - start + 1:
                    raise OSError(f"分段长度异常，起始偏移{start}")
                return block
        except (OSError, HTTPError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("分段重试耗尽")


def download_file(dest: Path, url: str, meta: dict) -> None:
    """背景：4B的首个分片有5329398712字节。
    前因：中断后仅检查文件末尾无法排除中间存在未写入的区间。
    过程：按偏移写入并登记已完成段，整文件核对LFS或Git摘要后才原子发布。
    后果：重复运行可复用完整分段，不覆盖已有正式文件。
    """
    size = meta["size"]
    partial = dest.with_suffix(dest.suffix + ".partial")
    progress = dest.with_suffix(dest.suffix + ".ranges")
    for path in (dest, progress, partial):
        check_storage(path, 0 if dest.exists() else size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size != size:
        raise ValueError(f"{dest}大小不符，保留原文件")
    if not dest.exists():
        with partial.open("r+b" if partial.exists() else "x+b") as output, progress.open("a+") as record:
            record.seek(0)
            done = {int(line) for line in record if line.strip().isdigit()} if partial.stat().st_size else set()
            with ThreadPoolExecutor(WORKERS) as pool:
                pending = {}
                offsets = iter(i for i in range(0, size, BLOCK) if i not in done)
                while True:
                    while len(pending) < WORKERS and (start := next(offsets, None)) is not None:
                        end = min(start + BLOCK, size) - 1
                        pending[pool.submit(read_range, url, start, end, size)] = start
                    if not pending:
                        break
                    task = next(as_completed(pending))
                    start = pending.pop(task)
                    check_storage(partial, BLOCK)
                    output.seek(start)
                    output.write(task.result())
                    output.flush()
                    record.write(f"{start}\n")
                    record.flush()
    source = dest if dest.exists() else partial
    with source.open("rb") as data:
        if "lfs" in meta:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
            expected = meta["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {size}\0".encode() + data.read()).hexdigest()
            expected = meta["blobId"]
    if digest != expected or source.stat().st_size != size:
        if source == partial:
            progress.write_text("")
        raise ValueError(f"{source}摘要不符，拒绝作为模型输入")
    if source == partial:
        partial.rename(dest)
        progress.unlink()
    print(f"verified {dest.name} {size}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="默认只读盘点，显式指定--fetch才联网")
    parser.add_argument("repo", choices=REVISIONS)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--source", choices=["hf", "modelscope"], default="hf")
    args = parser.parse_args()
    repo = args.repo
    name = Path(repo).name
    kind = "datasets" if repo in DATA else "models"
    local = LAB / kind / name
    # 共享模型可能直接位于/infra/hjb下，也可能在其models或datasets子目录中。
    for base in (INFRA / "hjb", INFRA / "hjb" / kind, INFRA, INFRA / kind):
        for candidate in (base / repo, base / name):
            if complete(candidate, repo):
                print(f"shared {candidate}")
                raise SystemExit(0)
    if not args.fetch:
        ready = complete(local, repo)
        print("local" if ready else "missing", local)
        raise SystemExit(int(not ready))
    revision = REVISIONS[repo]
    check_storage(local, 0)
    local.mkdir(parents=True, exist_ok=True)
    check_storage(local / ".fetch.lock", 0)
    with (local / ".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        response = requests.get(f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}?blobs=true", timeout=30)
        response.raise_for_status()
        info = response.json()
        if info["sha"] != revision:
            raise ValueError("上游版本与固定提交不符")
        files = {}
        for meta in info["siblings"]:
            key = meta["rfilename"]
            if repo in DATA:
                if key not in DATA[repo]:
                    continue
            elif not key.endswith((".safetensors", ".json", ".jinja", ".txt")):
                continue
            if args.metadata_only and key.endswith((".safetensors", ".parquet")):
                continue
            files[key] = meta
        check_storage(local, sum(m["size"] for k, m in files.items() if not (local / k).exists()))
        for key in sorted(files, key=lambda k: (k.endswith(".safetensors"), k)):
            prefix = "datasets/" if repo in DATA else ""
            url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{key}"
            if args.source == "modelscope" and "lfs" in files[key] and repo not in DATA:
                url = f"https://modelscope.cn/models/{repo}/resolve/master/{key}"
            download_file(local / key, url, files[key])
        if not args.metadata_only and not complete(local, repo):
            raise ValueError("下载后索引与文件不一致")
        print("metadata" if args.metadata_only else "local", local)
