"""Internal invariants shared by standalone model and full-package checks."""
import math
from collections import defaultdict

from .files import require


def group_cases(table):
    require(table["schema"] == "b300_tcgen05_timing_audit_v2", "时序表版本错误")
    groups = defaultdict(dict)
    for row in table["records"]:
        gpu, key = row["gpu"], row["case"]
        require(type(gpu) is int and gpu in range(8) and key not in groups[gpu],
                f"时序卡号错误或记录重复 GPU {gpu} {key}")
        groups[gpu][key] = row
    require(len(groups) == 8 and len(groups[0]) == 245
            and all(g.keys() == groups[0].keys() for g in groups.values()),
            "时序表应有每卡 245 个相同的 case，共 1960 条")
    return groups


def check_cases(gpu, extended, cases):
    require(extended["tcgen05"]["by_case"] == cases, "by_case 与主时序表不一致")
    pci = extended["pci_bus_id"].lower()
    source = ("baseline/tc/" if gpu < 2 else "tc/") + f"gpu{gpu}.csv"
    for key, rec in cases.items():
        require("0000" + rec["pci_bus_id"] + ".0" == pci, f"{key} PCI 地址不一致")
        ii = rec["initiation_interval_cycles"]
        require(ii["check_source"] == source and ii["check_case"] == key and ii["samples"] == 21,
                f"{key} 测量来源或样本数错误")
        lo, hi = ii["median_ci95_conditional"]
        require(0 < ii["p05"] <= lo <= ii["median"] <= hi <= ii["p95"],
                f"{key} 时序分位数无效")
        require(rec["cmd_fifo_depth"] is None and rec["true_latency_cycles"] is None,
                f"{key} 未识别的 FIFO 或延迟必须留空")
        if gpu >= 2:
            for field in ("first_observed_pressure_batch", "samples_file",
                          "sustained_logical_tflops", "single_mma_complete_cycles"):
                require(rec[field] is None, f"{key} 不允许移植短曲线 {field}")


def check_luts(units, cases):
    formats = {"mma_bf16": "bf16", "mma_f16": "fp16", "mma_fp8": "e4m3", "mma_nvfp4": "nvfp4"}
    total = 0
    for name, unit in units.items():
        lut = unit["initiation_interval_lut_by_mnk"] or {}
        named = {k for k in lut if not k.startswith(("1sm_", "2sm_"))}
        if name in formats:
            expected = {k for k in cases if k.startswith(formats[name] + "_g")}
            require(len(named) == 22 and named == expected, f"{name} 的 22 个 LUT 键不全或错位")
        else:
            require(not named, f"{name} 含额外 LUT 键")
        for k in named:
            require(lut[k] == cases[k]["initiation_interval_cycles"]["median"], f"{k} LUT 值错误")
        total += len(named)
    require(total == 88, f"每卡应有 88 个同名 LUT 值，实际 {total}")
    return total


def check_nvfp4(gpu, nv, audit, cases, quota, run):
    lut = nv["initiation_interval_lut_by_mnk"]
    require(not any("n256k64.f32.nvfp4" in k for k in lut), "旧 N256 K64 键仍在生效")
    changed = gpu in (2, 3, 5, 7)
    require(audit["selected_nvfp4_replaced"] is changed, "NVFP4 迁移标志错误")
    if not changed:
        return
    group = nv["cta_group_size"]
    key = f"nvfp4_g{group}_m{128 * group}_n256_k64"
    require(nv["source_probe"] == f"tc/long.csv#gpu={gpu}&case={key}", "NVFP4 来源不匹配")
    case = cases[key]
    sustained = case["long_observation"]["logical_tflops"]
    burst = (nv["work_per_wave_inst"] * 148 / group / case["initiation_interval_cycles"]["median"]
             * quota["active_clock_mhz_burst"] / 1e6)
    for field, expected in (("sustained", sustained), ("burst", burst)):
        require(math.isclose(nv["peak_rate_tops_" + field], expected, rel_tol=1e-12),
                f"NVFP4 {field} 与时序或时钟投影不符")
    if run:
        source = audit["drain_source"]
        require(source["file"] == f"fixed/by_pci/tensor{gpu}.json", "NVFP4 drain 来源错误")
        probe = run.json(source["file"])["compute_subsystem"]["tensor_core"]["blackwell_tcgen05"]
        require(probe[source["case"]]["single_group_drain_cycles"] == nv["single_group_drain_cycles"] > 0,
                "NVFP4 drain 与主程序实测不符")


def check_profile(profile, spec, cases, run):
    gpu, uuid = spec["gpu"], spec["uuid"]
    sup = profile["supplement"]
    extended = sup["extended"]
    require(extended["uuid"] == uuid and profile["profile_id"].endswith("_" + uuid)
            and extended["gpu"] == gpu == sup["input"]["device_id"], "GPU 或 UUID 与索引不符")
    q, units = profile["quota"], profile["compute"]["units"]
    for name, expected in {"active_clock_mhz_sustained": None, "nvhbi_energy_pj_per_bit": None,
                           "supports_tcgen05_int8": False, "supports_legacy_warp_imma_int8": True,
                           "supports_fp32_mma": False}.items():
        require(q[name] is expected, f"quota.{name} 应为 {expected}")
    require("mma_f32" not in units and q["reserved_shared_mem_per_block_bytes"] == 1024
            and q["max_active_clusters_per_wave_lut"], "计算单元、共享内存保留量或簇占用表异常")
    require(profile["memory"]["tlb_large_span_extra_ns"] is None, "未识别的 TLB 代价应为空")
    copy = sup["address_audit_1051"]["movement_0547"]
    require(profile["movement"]["sm_copy_bw_gbs"] == 2 * copy["sm_copy_payload_GBps"],
            "SM 复制必须使用读写合计 GB/s")
    for name in ("compute.units.mma_nvfp4.peak_rate_tops_burst",
                 "atomics.block_bucket_64way_retention_ratio", "interconnect.p2p_min_latency_us"):
        values = [r["value"] for r in profile["fitted_records"] if r["param_name"] == name]
        actual = profile
        for field in name.split("."):
            actual = actual[field]
        require(values == [actual], f"拟合记录不符或重复 {name}")
    check_cases(gpu, extended, cases)
    check_nvfp4(gpu, units["mma_nvfp4"], sup["audit"], cases, q, run)
    return check_luts(units, cases)
