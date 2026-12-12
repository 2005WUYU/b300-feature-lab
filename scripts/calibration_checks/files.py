"""Only read ordinary data files under the supplied directory."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"JSON 重复键 {key}")
        obj[key] = value
    return obj


def number(token):
    value = float(token)
    require(math.isfinite(value), f"非有限数 {token}")
    return value


class Files:
    def __init__(self, path):
        self.root = Path(path).resolve(strict=True)
        require(self.root.is_dir(), f"需要目录 {path}")

    def path(self, name):
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, f"非法路径 {name}")
        path = (self.root / relative).resolve()
        require(self.root in path.parents and path.is_file(), f"文件不存在或超出目录 {name}")
        return path

    def json(self, name):
        try:
            return json.loads(self.path(name).read_text(encoding="utf-8"),
                              object_pairs_hook=unique_object, parse_constant=number,
                              parse_float=number)
        except ValueError as exc:
            raise ValueError(f"{name} {exc}") from exc

    def rows(self, name):
        with self.path(name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            keys = reader.fieldnames
            require(keys and len(set(keys)) == len(keys), f"{name} 表头缺失或重复")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{name} 第 {reader.line_num} 行字段数错误")
                yield row

    def verify(self, name, expected):
        digest = hashlib.sha256()
        with self.path(name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected, f"SHA256 不匹配 {name}")


def locate(path):
    """A direct model path intentionally does not infer permission to read its parent."""
    files = Files(path)
    nested = Path("runs/b300_audit_20261212_1051")
    if (files.root / nested).is_dir():
        files.path(nested / "model/node_audit.json")
        files = Files(files.root / nested)
    if (files.root / "model").is_dir():
        files.path("model/node_audit.json")
        return Files(files.root / "model"), files
    require((files.root / "node_audit.json").is_file(), "未找到 1051 的 model/node_audit.json")
    return files, None


def check_index(node):
    require(node["schema"] == "b300_node_audit_v2", "node_audit.json 版本不支持")
    require(node["timing_records"] == 1960 and node["timing_named_lut_slots"] == 704,
            "索引声明数量应为 1960 条时序和 704 个 LUT 值")
    require(node["short_curves_only"] == [0, 1] and node["nvfp4_scalar_changed"] == [2, 3, 5, 7],
            "短曲线或 NVFP4 来源卡号异常")
    cards = {}
    uuids = set()
    for spec in node["profile_index"]:
        gpu, uuid = spec["gpu"], spec["uuid"]
        require(type(gpu) is int and gpu in range(8) and gpu not in cards, f"GPU 编号重复或无效 {gpu}")
        require(spec["file"] == f"model/gpu{gpu}_audit.json", f"GPU {gpu} 索引路径错误")
        require(re.fullmatch(r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", uuid)
                and uuid not in uuids, f"GPU {gpu} UUID 重复或无效 {uuid}")
        cards[gpu] = spec
        uuids.add(uuid)
    require(len(cards) == 8, "索引必须包含 GPU 0–7")
    return cards
