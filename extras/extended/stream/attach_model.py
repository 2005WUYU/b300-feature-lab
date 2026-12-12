#!/usr/bin/env python3
"""Build read-only-compatible HardwareProfile extensions offline, with no GPU dependencies."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median

CARDS = range(8)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def baseline(root):
    (archive,) = (root / "baseline").glob("*.tar.gz")
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    sha = digest.hexdigest()
    require(sha == Path(str(archive) + ".sha256").read_text().split()[0], "baseline hash")
    wanted = {"initial.csv", "before.txt"}
    for g in CARDS:
        wanted.update([f"full/gpu{g}_model.json", f"full/gpu{g}_all.json", f"smid_gpu{g}.log"])
    result = {}
    with tarfile.open(archive, "r|gz") as f:
        for m in f:
            key = m.name.partition("/isolated/")[2]
            if key in wanted and m.isfile():
                require(key not in result, key)
                result[key] = f.extractfile(m).read()
    require(result.keys() == wanted, str(wanted - result.keys()))
    return result, dict(path=archive.relative_to(root).as_posix(), sha256=sha)


def identity(indices, report):
    cards = {}
    parts = re.split(r"^GPU (\S+)\s*$", report, flags=re.M)
    by_bus = dict(zip(parts[1::2], parts[2::2]))
    for idx, bus, *_ in list(csv.reader(io.StringIO(indices), skipinitialspace=True))[1:]:
        block = by_bus[bus]
        uuid = re.search(r"GPU UUID\s+: (GPU-\S+)", block)[1]
        watts = re.search(r"Current Power Limit\s+: ([0-9.]+) W", block)
        cards[int(idx)] = (bus, uuid, float(watts[1]) if watts else None)
    require(
        cards.keys() == set(CARDS) and len({x[1] for x in cards.values()}) == 8, "card identities"
    )
    return cards


def table(text):
    def parse(s):
        if s in ("True", "False"):
            return s == "True"
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s

    return [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(io.StringIO(text))]


def aggregate(rows, keys, stats):
    groups = defaultdict(list)
    for row in rows:
        require(row.get("errors", 0) == row.get("nonfinite", 0) == 0, "invalid samples")
        groups[tuple(row[k] for k in keys)].append(row)
    require(groups, "empty samples")
    return [
        dict(
            zip(keys, key),
            trials=len(vals),
            **{k + "_median": median(r[k] for r in vals) for k in stats},
        )
        for key, vals in sorted(groups.items())
    ]


def attach_tc(units, rows, bus):
    names = dict(mma_bf16="bf16", mma_f16="fp16", mma_fp8="e4m3", mma_nvfp4="nvfp4")
    by_case = {}
    for row in rows:
        ident = row["case"]
        require(ident not in by_case and bus.lower()[4:-2] == row["pci_bus_id"], ident)
        require(row["logical_flops_per_mma"] == 2 * row["m"] * row["n"] * row["k"], ident)
        by_case[ident] = row
    for name, unit in units.items():
        if ".blackwell_tcgen05." not in (unit.get("source_probe") or ""):
            continue
        m, n, k = unit["mma_tile_mnk"]
        require(unit["work_per_wave_inst"] == 2 * m * n * k, name)
        unit["true_latency_ticks"] = None
        if name not in names:
            continue
        prefix = names[name] + "_g"
        for case, row in by_case.items():
            if case.startswith(prefix):
                unit["initiation_interval_lut_by_mnk"][case] = row["initiation_interval_cycles"][
                    "median"
                ]
                if case == f"{prefix}{unit['cta_group_size']}_m{m}_n{n}_k{k}":
                    unit["commit_mbar_drain_base_cycles"] = row["commit_mbar_drain_base_cycles"][
                        "median"
                    ]
    return by_case


def build(root):
    old, archive = baseline(root)
    prior = identity(old["initial.csv"].decode(), old["before.txt"].decode())
    products = {}
    for g in CARDS:
        hashes = {}

        def read(path):
            data = (root / path).read_bytes()
            hashes[path] = hashlib.sha256(data).hexdigest()
            return data.decode()

        def rows(path, card=False):
            return [r for r in table(read(path)) if not card or r["gpu"] == g]

        bus, uuid, watts = identity(read("env/all8_before.csv"), read("env/start.txt"))[g]
        require(prior[g][:2] == (bus, uuid), "mismatched device")
        src = f"full/gpu{g}_model.json"
        raw = old[f"full/gpu{g}_all.json"]
        profile = json.loads(old[src])
        origin = profile["supplement"]["input"]
        require(origin["device_id"] == g == json.loads(raw)["device_meta"]["device_id"], src)
        require(origin["sha256"] == hashlib.sha256(raw).hexdigest(), src)
        profile["profile_id"] += "_" + uuid
        q, mem, units = profile["quota"], profile["memory"], profile["compute"]["units"]
        (dev,) = [r for r in json.loads(read("env/devices.json")) if r["index"] == g]
        require(q["cu_count"] == dev["SMs"], "SMs")
        ext = profile["supplement"]["extended"] = dict(
            version=1,
            gpu=g,
            pci_bus_id=bus,
            uuid=uuid,
            input_sha256=hashes,
            baseline=dict(
                archive, model="isolated/" + src, reserved="isolated/" + f"smid_gpu{g}.log"
            ),
            driver_query=dev,
            node_reference_only=[
                "model/node_supplement.json",
                "analysis/nccl.csv",
                "analysis/de.csv",
            ],
            peer_sources_only={
                k: v
                for k, v in {
                    "tcgen05": [0, 1],
                    "locality": [2, 3],
                    "rewrite": [3],
                    "regimes": [2],
                    "ozaki_requests": [6],
                    "decompression": [7],
                }.items()
                if g not in v
            },
        )
        require(
            {"vfma_f64", "mma_f64", "mma_i8"} <= units.keys() and "mma_f32" not in units, "units"
        )
        require(
            q["supports_legacy_warp_imma_int8"]
            and q["supports_tcgen05_int8"] is False
            and q["supports_fp32_mma"] is False,
            "precision capability flags",
        )
        q.update(
            supports_int8_mma=None,
            enforced_power_limit_watts=watts,
            nvhbi_energy_pj_per_bit=None,
            reserved_shared_mem_per_block_bytes=int(
                re.search(rb"reserved_shared_bytes=(\d+)", old[f"smid_gpu{g}.log"])[1]
            ),
        )
        occ = rows("features/clusters.csv", True)
        ext["cluster_occupancy"] = occ
        require(
            len({(r["threads_per_cta"], r["dynamic_smem_kib"], r["cluster_ctas"]) for r in occ})
            == len(occ)
            == 75,
            "clusters",
        )
        lut = q["max_active_clusters_per_wave_lut"] = {}
        for r in occ:
            if r["threads_per_cta"] == 128:
                lut.setdefault(str(r["cluster_ctas"]), {})[str(r["dynamic_smem_kib"])] = r[
                    "max_active_clusters"
                ]
        require(len(lut) == 5 and all(len(v) == 5 for v in lut.values()), "occupancy LUT")
        tc = json.loads(read("tcgen/tcgen05_timing.json")) if g in (0, 1) else {}
        cases = attach_tc(units, [r for r in tc.get("records", []) if r["gpu"] == g], bus)
        if tc:
            require(cases, "tcgen05 timing")
            ext["tcgen05"] = dict(measurement=tc["measurement"], by_case=cases)

        mem["hbm_bw_vs_cross_die_ratio_lut"] = None
        topology = mem["die_topology"] = dict(
            dies_per_package=None,
            smids_per_die=None,
            l2_bytes_per_die=None,
            readonly_local_copy_cycles=None,
            remote_write_invalidation_cycles=None,
        )
        if g in (2, 3):
            sm = rows(f"chiplet/stream/gpu{g}/sm.csv")
            groups = {str(j): sorted(r["smid"] for r in sm if r["group"] == j) for j in (0, 1)}
            require(len(set(groups["0"] + groups["1"])) == dev["SMs"] == len(sm), "groups")
            topology["empirical_groups_only"] = groups
            ext["group_stream_GBps"] = rows("chiplet/stream_summary.csv", True)
            ext["apparent_board_delta_pj_per_bit"] = rows("chiplet/apparent_bit_energy.csv", True)
        if g == 3:
            ext["group_rewrite_cycles"] = rows("chiplet/rewrite_summary.csv")
        if g == 2:
            regimes = ext["regimes"] = [
                r for r in rows("chiplet/regimes.csv") if r["trim_seconds"] == 5
            ]
            q["sustained_clock_mhz_by_regime"] = {r["regime"]: r["sm_median"] for r in regimes}
        ext["ozaki_execution_confirmed"] = None
        if g == 6:
            read("features/oz_kernels.txt")
            ext["fp64_library_requests"] = aggregate(
                rows("features/ozaki.csv"),
                ["n", "mode", "bits"],
                ["us", "tflops", "frobenius_rel", "max_abs_vs_native"],
            )
        if g == 7:
            for short, mode, key in [("de", "DE", "hardware"), ("sw", "SM", "software")]:
                tab = profile["movement"][key + "_decompression_lut"] = {}
                for code in [1, 2, 4]:
                    r = [x for x in rows(f"system/{short}_{code}.csv") if x["mode"] == mode]
                    for sample in r:
                        for time in ("device_us", "host_us"):
                            sample[time + "_per_submit"] = sample[time] / sample["submits"]
                    tab[r[0]["algorithm"]] = aggregate(
                        r,
                        ["block_B", "batch", "compressed_block_B", "submits"],
                        [
                            "device_us",
                            "host_us",
                            "device_us_per_submit",
                            "host_us_per_submit",
                            "output_GBps",
                        ],
                    )
                require(len(tab) == 3, key)
        products[f"gpu{g}_extended.json"] = (
            json.dumps(profile, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            + "\n"
        )
    return products


README = """# B300 单卡扩展模型

每份 gpuN_extended.json 可用 fitters/profile_schema_py.py 的 HardwareProfile.load_json 读取。保留原 schema_version 和拟合记录，profile_id 增加 GPU UUID。基线来自 baseline/*.tar.gz 内 isolated/full/gpuN_model.json，脚本同时校验归档、原始 all JSON 哈希及前后两轮的 PCI 地址和 UUID。supplement.extended（下称 E）记录本轮扩展、来源哈希和同机参考卡号。路径相对数据包根目录。基线与本轮为不同时间的测量，未做统一频率换算。

1. **异步 MMA**。compute.units 的 tcgen05 工作量按一个发射者完整 2MNK 计。原始 1sm/2sm 键沿用基线吞吐折算。GPU 0、1 从 tcgen/tcgen05_timing.json 新增同格式 SMEM 曲线键与所选形状的 T(0) 中位数。按 E.tcgen05.by_case 查全部形状，II 为 (T64−T32)/32，T(0) 包含计时、控制与等待。稀疏的逻辑量与非零量分列。发射增量、压力拐点及 MX 差值均只作观测，真实依赖延迟、纯入队时间、硬件 FIFO 深度和独立取比例因子代价未识别，保留 null。
2. **局部性**。GPU 2、3 的 memory.die_topology.empirical_groups_only 是响应分组。E.group_stream_GBps 按 scope、mode 和 remote_pct 查有效带宽，−1 为双组。GPU 3 的 E.group_rewrite_cycles 按写者、地址分组与遍历轮次查周期。物理 die 数、归属、分片容量、副本和失效延迟、物理跨 die 带宽表均为 null。不得将分组直接替作物理 die。
3. **功耗与频率**。quota 的功率上限来自 env/start.txt 的当前 GPU 功率限制。GPU 2 的分工况频率来自 chiplet/regimes.csv，剔除前 5 秒后取 SM MHz 中位数，详见 E.regimes。E.apparent_board_delta_pj_per_bit 是板级差分估计，专属互连能耗留空。基线时钟未被覆盖。
4. **簇驻留**。各卡分别读取 features/clusters.csv 的 CUDA API 查询值。quota.max_active_clusters_per_wave_lut 先按簇内 CTA 数，再按动态共享内存 KiB 字符串索引，默认每 CTA 128 线程，值为全卡最大活跃簇数。E.cluster_occupancy 保留三个线程档位。实际内核还受寄存器等约束。预留字节来自基线各卡 isolated/smid_gpuN.log。
5. **能力与实现**。旧 supports_int8_mma 留空，按 tcgen05 和传统 IMMA 两个开关选择。无 FP32 MMA，vfma_f64 与原生 m8n8k4 DMMA 独立。GPU 6 的 E.fp64_library_requests 为库请求模式，features/oz_kernels.txt 可见 d884，无法确认 Ozaki 路径。env/devices.json 保留各卡解压能力。仅 GPU 7 在 movement 下按算法分列硬件 DE 和软件 SM 解压，数据来自 system/de_*.csv 与 sw_*.csv 单独运行的重复中位数，按块字节数、批量和压缩块字节数匹配。device_us_median 和 host_us_median 对应整段 submits 次提交，单批摊销时间取带 per_submit 的字段。

其他卡的测量仅以 E.peer_sources_only 引用。节点 NCCL 与解压汇总另见 model/node_supplement.json、analysis/nccl.csv、analysis/de.csv，均不灌入单卡模型。null 表示未知或未测，不当作零值。

在解包后运行 `python3 -B 路径/attach_model.py 数据包根目录 --check` 逐字节复验。去掉 --check 可生成缺失模型，遇到已有内容不同的文件将停止。只使用 Python 标准库，不解压基线到磁盘。
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    outputs = build(args.root)
    outputs["README.md"] = README
    target = args.root / "model"
    missing = {}
    for name, data in outputs.items():
        path = target / name
        if path.exists() or args.check:
            require(path.read_bytes() == data.encode(), f"different file {path}")
        else:
            missing[path] = data
    if missing:
        target.mkdir(exist_ok=True)
        for path, data in missing.items():
            with path.open("xb") as f:
                f.write(data.encode())
    print(f"Validated {len(outputs)-1} profiles + README, wrote {len(missing)} files.")
