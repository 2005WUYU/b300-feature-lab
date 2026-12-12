"""Read-only integrity and physical-unit checks for b300_audit_20261212_1051."""
from .atomics import check_atomics
from .clocks import check_clocks
from .files import check_index, locate, require
from .models import check_profile, group_cases

INPUTS = {
    "analysis/profiles.csv", "analysis/timing.csv", "analysis/dimensions.csv", "analysis/health.csv",
    "analysis/fixed_identity.csv", "analysis/fixed_nvfp4.csv", "analysis/fixed_red.csv",
    "analysis/nccl.csv", "analysis/random_routes.csv", "model/tcgen05_timing_audit.json",
    "tc/long.csv", "tc/reference_01.csv", "tc/blind.csv", "mem/model_check.csv",
    "scale/raw/proof.csv", "scale/migration.json", "profiles/before_after.csv",
    "random/summary.csv", "random/neighbors.csv",
}


def check_tables(run, cards, groups):
    profile_rows = list(run.rows("analysis/profiles.csv"))
    require(len(profile_rows) == 8 and {int(r["gpu"]) for r in profile_rows} == set(cards),
            "analysis/profiles.csv GPU 数量或编号错误")
    for row in profile_rows:
        spec = cards[int(row["gpu"])]
        require(all(row[k] == spec[k] for k in ("uuid", "file", "sha256")),
                f"analysis/profiles.csv 索引不同 GPU {row['gpu']}")
    identities = set()
    for row in run.rows("analysis/fixed_identity.csv"):
        gpu = int(row["gpu"])
        pci = row["cuda_pci_bus_id"].lower()
        identities.add((gpu, row["suite"], row["when"], row["level"]))
        require(row["nvml_uuid"] == cards[gpu]["uuid"]
                and pci == next(iter(groups[gpu].values()))["pci_bus_id"] + ".0",
                f"analysis/fixed_identity.csv GPU {gpu} 的 PCI 或 UUID 不符")
    require(len(identities) == 64, "缺少 GPU 的采集前后身份记录")
    seen = set()
    for row in run.rows("analysis/timing.csv"):
        gpu, key = int(row["gpu"]), row["case"]
        rec = groups[gpu][key]
        ii = rec["initiation_interval_cycles"]
        values = dict(rec["long_observation"], cycles=ii["median"], p05=ii["p05"], p95=ii["p95"],
                      cta_group=rec["cta_group"], issuer_smid=rec["issuer_smid"])
        require((gpu, key) not in seen and row["source"] == ii["check_source"]
                and all(float(row[k]) == v for k, v in values.items()),
                f"analysis/timing.csv GPU {gpu} {key} 重复或数据不符")
        seen.add((gpu, key))
    require(len(seen) == 1960, "analysis/timing.csv 应有 1960 条时序")
    dimensions = list(run.rows("analysis/dimensions.csv"))
    require(len(dimensions) == 42, "analysis/dimensions.csv 应有 42 项")
    for row in dimensions:
        if row["source"]:
            run.path(row["source"])
    proof = list(run.rows("scale/raw/proof.csv"))
    require(sum(int(r["checked"]) for r in proof) == 30670848
            and sum(int(r["right_mismatch"]) for r in proof) == 3932160,
            "NVFP4 缩放覆盖或旧版对照错误数与审计不符")


def validate(path, raw=False):
    model, run = locate(path)
    require(not raw or run is not None, "--raw 需要完整 1051 运行目录或交付根目录")
    node = model.json("node_audit.json")
    cards = check_index(node)
    timing = "tcgen05_timing_audit.json"
    model.verify(timing, node["inputs"]["model/" + timing])
    groups = group_cases(model.json(timing))
    if run:
        require(node["inputs"].keys() == INPUTS, "node.inputs 的 19 个输入路径不齐或被替换")
        for name, sha in node["inputs"].items():
            run.verify(name, sha)
        check_tables(run, cards, groups)
    count = 0
    for gpu, spec in cards.items():
        name = f"gpu{gpu}_audit.json"
        try:
            model.verify(name, spec["sha256"])
            profile = model.json(name)
            count += check_profile(profile, spec, groups[gpu], run)
            check_atomics(profile, spec, run if raw else None)
            if raw:
                check_clocks(run, gpu, groups[gpu], profile["supplement"]["audit"]["timing_sha256"])
        except (ValueError, LookupError, TypeError, ArithmeticError, AttributeError) as exc:
            raise ValueError(f"{name} {type(exc).__name__} {exc}") from exc
    require(count == 704, "同名 LUT 总数不是 704")
    result = "通过 8 张 GPU 与 UUID、模型哈希、1960 条时序、704 个同名 LUT 值及关键字段"
    if run:
        result += "，已核验 19 项输入哈希"
    if raw:
        result += "，已复算 246960 条时钟及 4416 条原子采样（含预热）"
    return result
