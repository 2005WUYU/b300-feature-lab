import csv, math, statistics, re, sys, collections, json
from pathlib import Path

root = Path(sys.argv[1])
audit = {}


def get(fn):
    return list(csv.DictReader((root / fn).open()))


def save(fn, rows):
    with (root / fn).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(rows, keys):
    d = collections.defaultdict(list)
    for row in rows:
        d[tuple(row[k] for k in keys)].append(row)
    return d


def median(a):
    return statistics.median(a)


def measure(a, key):
    A = list(a)
    assert len(A) >= 2 and all(map(math.isfinite, A))
    q = statistics.quantiles(A, n=100, method="inclusive")
    return {
        key: median(A),
        key + "_p05": q[4],
        key + "_p95": q[94],
        key + "_cv_pct": 100 * statistics.stdev(A) / abs(statistics.mean(A)) if sum(A) != 0 else "",
    }


def summary(rows, keys, metrics):
    result = []
    for keyset, r in group(rows, keys).items():
        line = dict(zip(keys, keyset), samples=len(r))
        for metric in metrics:
            line.update(measure([float(i[metric]) for i in r], metric))
        result.append(line)
    return result


def pack(seq):
    return sum(v << (8 * i) for i, v in enumerate(seq))


def check_transfer(g):
    rows = get(f"gpu{g}.transfer_words.csv")
    nbad = 0
    assert len(rows) == 19 * 128 * 3
    for x in rows:
        rank, row, fmt, b = [int(x[k]) for k in ["rank", "row", "shape", "bits"]]
        for i in range(8):
            old = (rank * 128 + row) * 8 + i + 1
            if fmt == 0:
                gold = old + (8 if row % 32 != 31 else 0)
            elif (fmt == 6 and row % 32) or (fmt in [2, 3, 4, 5] and i >= 4):
                gold = old
            else:
                vals = [
                    ((5 * rank + 4 * (i % 4) + j + 1) % 2**b) * (4 if b == 4 else 1)
                    for j in range(4)
                ]
                gold = pack(vals)
            if int(x["w" + str(i)], 16) != gold:
                if nbad < 2:
                    print("transfer mismatch", x, i, hex(gold))
                nbad += 1
    print("transfer", g, len(rows) * 8, nbad)
    assert not nbad
    audit[f"transfer{g}"] = {"words": len(rows) * 8, "wrong": nbad}


def check_matrix(g):
    rows = list(csv.reader((root / f"gpu{g}.matrix_words.csv").open()))[1:]
    assert len(rows) == 15 * 29
    bad = 0
    nwords = 0
    for x in rows:
        store, trans, b, n, w, warp = map(int, x[:6])
        assert len(x[6:]) == n * 32 * (2 if not store and trans else 1)
        for z, actual in enumerate(x[6:]):
            reg, lane = divmod(z, 32)
            vals = []
            for j in range(4):
                if store:
                    src_lane = lane // 8 + 16 * (lane % 2) + 4 * j
                    src_byte = 2 * ((lane // 2) % 2) + (lane // 4) % 2
                    value = src_lane * 4 + src_byte + 67 * reg
                elif trans:
                    row = 16 * (reg // 2) + 4 * (lane % 4) + j
                    col = lane // 4 + 8 * (reg % 2)
                    value = 17 * row + col
                else:
                    row = 8 * reg + lane // 4
                    col = 4 * (lane % 4) + j
                    value = 17 * row + col
                vals.append((value + 5 * warp + 1) % 2**b)
            if int(actual, 16) != pack(vals):
                if bad < 3:
                    print("matrix mismatch", x[:6], z, actual, hex(pack(vals)))
                bad += 1
            nwords += 1
    print("matrix", g, nwords, bad)
    assert not bad
    audit[f"matrix{g}"] = {"words": nwords, "wrong": bad}


for g in [0, 1]:
    check_transfer(g)
    check_matrix(g)


# Exact central order-statistic interval for the sample median model. Only
# describes within-run uncertainty conditional on independent repetitions.
def evidence(x):
    x = sorted(x)
    n = len(x)
    tail = 0
    lo = 0
    for i in range(n // 2):
        tail += math.comb(n, i) / 2**n
        if 2 * tail > 0.05:
            break
        lo = i + 1
    q = statistics.quantiles(x, n=100, method="inclusive")
    return {
        "median": median(x),
        "median_ci95_conditional": [x[lo - 1], x[n - lo]] if lo else None,
        "samples": n,
        "p05": q[4],
        "p95": q[94],
    }


def diff(x, y, scale=1):
    return [(a - b) / scale for a, b in zip(x, y)]


cases = {
    t[0]: t[1:] for t in (line.split() for line in (root / "cases.txt").read_text().splitlines())
}
assert len(cases) == 245
batches = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64]
records = []
short = []
curves = []
ops = [
    "f16",
    "f16.tmem_a",
    "f8f6f4",
    "f8f6f4.tmem_a",
    "mxf8f6f4",
    "mxf4nvf4",
    "mxf4",
    "sp.f16",
    "sp.f8f6f4",
    "sp.mxf8f6f4",
    "sp.mxf4nvf4",
    "sp.mxf4",
]
for g in (0, 1):
    checks = (root / f"gpu{g}.curves.log").read_text().splitlines()
    pci = checks[0].split("pci=")[1].split()[0]
    assert len(checks) == 246
    total = 0
    for s in checks[1:]:
        obs, expected = map(int, re.search(r"count=(\d+)/(\d+)", s).groups())
        assert obs == expected and "bad=0 failed=0/148" in s
        total += obs
    audit[f"curves{g}"] = {"configs": len(checks) - 1, "nonzero_elements": total, "bad": 0}
    pieces = (root / f"gpu{g}.curves.csv").read_text().split("@")[1:]
    assert len(pieces) == len(cases)
    by_case = {}
    for piece in pieces:
        name, data = piece.split("\n", 1)
        raw = list(csv.DictReader(data.splitlines()))
        assert name not in by_case and name in cases
        by_case[name] = raw
    for name, raw in by_case.items():
        op, grp, m, n, k, fmt = map(int, cases[name][:6])
        rep, loops = map(int, cases[name][-2:])
        I = {b: [] for b in batches}
        C = {b: [] for b in batches}
        rates = []
        sm = set()
        for x in raw:
            if x["mode"] == "batch":
                b = int(x["k_count"])
                issue = int(x["issue_cycles"])
                done = int(x["complete_cycles"])
                assert 0 < issue < done
                I[b].append(issue)
                C[b].append(done)
                sm.add(int(x["smid"]))
            else:
                delta = float(x["hi_ms"]) - float(x["lo_ms"])
                assert delta > 0
                work = 2 * m * n * k * (148 // grp) * 32 * (int(x["hi"]) - int(x["lo"]))
                y = float(x["logical_tflops"])
                assert math.isclose(y, work * 1e-9 / delta, rel_tol=1e-6)
                rates.append(y)
        assert len(rates) == loops and len(sm) == 1
        info = dict(
            gpu=g,
            pci_bus_id=pci,
            case=name,
            kind=ops[op],
            a_source="TMEM" if op in (1, 3) else "SMEM",
            cta_group=grp,
            m=m,
            n=n,
            k=k,
            format_id=fmt,
            structured_sparse=op >= 7,
        )
        for b in batches:
            assert len(I[b]) == rep
            curves.append(
                dict(
                    gpu=g,
                    case=name,
                    k_count=b,
                    samples=rep,
                    **measure(I[b], "issue_cycles"),
                    **measure(C[b], "complete_cycles"),
                )
            )
        ii = diff(C[64], C[32], 32)
        front = diff(I[3], I[1], 2)
        step = median(ii)
        increments = {j: median(I[j]) - median(I[j - 1]) for j in range(2, 11)}
        candidates = [
            j for j in range(3, 10) if increments[j] > 0.5 * step and increments[j + 1] > 0.5 * step
        ]
        knee = min(candidates) if candidates and increments[2] < 0.5 * step else None
        scale_delta = None
        if (
            name.startswith(("mx_e4m3_", "mx_e5m2_", "mx_e2m3_", "mx_e3m2_", "mx_e2m1_"))
            and name[3:] in by_case
        ):
            ref = [
                int(x["complete_cycles"])
                for x in by_case[name[3:]]
                if x["mode"] == "batch" and x["k_count"] == "1"
            ]
            scale_delta = evidence(diff(C[1], ref))
        record = dict(
            info,
            issuer_smid=next(iter(sm)),
            logical_flops_per_mma=2 * m * n * k,
            physical_nonzero_flops_per_mma=(1 if op >= 7 else 2) * m * n * k,
            issue_enqueue_cycles=None,
            cmd_fifo_depth=None,
            true_latency_cycles=None,
            block_scale_tmem_fetch_extra_cycles=None,
            initiation_interval_cycles=evidence(ii),
            front_end_increment_1_to_3_cycles=evidence(front),
            first_observed_pressure_batch=knee,
            adjacent_issue_medians_delta_cycles=increments,
            empty_issue_clock_cycles=evidence(I[0]),
            one_issue_clock_cycles=evidence(I[1]),
            commit_mbar_drain_base_cycles=evidence(C[0]),
            after_empty_issue_clock_to_wait_done_cycles=evidence(diff(C[0], I[0])),
            single_mma_complete_cycles=evidence(C[1]),
            mx_minus_same_format_dense_1_mma_complete_cycles=scale_delta,
            sustained_logical_tflops=evidence(rates),
            samples_file=f"gpu{g}.curves.csv",
            samples_section="@" + name,
        )
        records.append(record)
        short.append(
            dict(
                info,
                front_1_to_3=median(front),
                first_pressure_batch=knee,
                empty_total=median(C[0]),
                one_total=median(C[1]),
                ii_32_to_64=step,
                mx_minus_dense=scale_delta["median"] if scale_delta else "",
                **measure(rates, "logical_tflops"),
            )
        )
model = {
    "schema": "b300_tcgen05_timing_v1",
    "build_sha256": (root / "curves.sha256").read_text().split()[0],
    "measurement": {
        "timer": "SM cycles from issuer clock. CTA leader selected once by elect.sync. One CTA group per clock curve.",
        "batch_definition": "T(k) from clock before k MMAs to clock after commit and wait. Empty T(0) includes clocks, branch path and wait.",
        "issue_scope": "Timestamp before commit. Increment from k=1 to k=3 includes ptxas scheduling and readout. No unique hardware enqueue or queue depth identified.",
        "initiation_interval_cycles": "(T(64) - T(32)) / 32 per CTA group using paired repetition indices.",
        "pressure_batch": "First k in 3..9 with both adjacent issue deltas k and k+1 greater than half the sustained interval, and delta at k=2 below half. Only an observed knee.",
        "mx_delta_scope": "Difference of T(1) between MX and matching dense format, shape and group. Includes distinct encodings and wait costs.",
        "confidence": "Median order statistic interval at least 95 percent under independent within-run samples. Successive samples may correlate. No correction for systematic timing overhead or independent clock domains. Verify against both devices.",
        "units": "SM clock cycles per issuing CTA group, decimal TFLOP/s on all 148 SMs. Sparse logical work counts zeros. Nonzero work excludes structural zeros.",
        "null_reason": "No isolated measurement of the pure enqueue latency, physical FIFO capacity, standalone scale fetch, or pure array latency.",
        "shape_table": "summary_curves.csv",
        "sweep_table": "summary_batches.csv",
    },
    "records": records,
}
(root / "tcgen05_timing.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
save("summary_curves.csv", short)
save("summary_batches.csv", curves)
print("models", len(records))


def both(file):
    return [dict(gpu=g, **x) for g in (0, 1) for x in get(file.format(g))]


width = both("gpu{}.width.csv")
assert len(width) == 2 * 120 * 31
for x in width:
    f = lambda k: int(x[k])
    payload = (
        (f("hi") - f("lo"))
        * f("depth")
        * f("n")
        * f("warps")
        * 32
        * 4
        / (f("hi_cycles") - f("lo_cycles"))
    )
    assert f("local_bytes") == 0 and math.isclose(
        payload, float(x["payload_B_per_cycle_sm"]), abs_tol=1e-6
    )
for g in [0, 1]:
    logs = (root / f"gpu{g}.width.log").read_text()
    assert logs.count("errors=0") == 120
    audit[f"width{g}"] = {"groups": 120, "sample_count": 31, "bad": 0}
save(
    "summary_width.csv",
    summary(
        width,
        ["gpu", "n", "pack", "store", "depth", "warps", "regs"],
        ["payload_B_per_cycle_sm", "cell_span_B_per_cycle_sm"],
    ),
)
lat = both("gpu{}.latency.csv")
for x in lat:
    assert not int(x["error_mask"])
    x["cycles_per_operation"] = int(x["cycles_total"]) / (
        16 * (256 - 32) if x["test"] in ["read_add_write", "read_address_chain"] else 1
    )
assert len(lat) == 2 * 23 * 257
save(
    "summary_latency.csv",
    summary(
        [x for x in lat if int(x["trial"]) >= 8],
        ["gpu", "test", "ctas", "rank", "cols"],
        ["cycles_a", "cycles_b", "cycles_total", "cycles_per_operation"],
    ),
)
mx = both("gpu{}.matrix.csv")
assert len(mx) == 2 * 15 * 4 * 31
for x in mx:
    f = lambda k: int(x[k])
    regs = f("repeats") * (2 if f("trans") and not f("store") else 1)
    rate = 32 * regs * f("warps") * 128 * (256 - 32) / (f("hi_cycles") - f("lo_cycles"))
    assert math.isclose(rate, float(x["register_B_per_cycle_sm"]), rel_tol=1e-5)
save(
    "summary_matrix.csv",
    summary(
        mx,
        ["gpu", "store", "trans", "bits", "repeats", "warps"],
        ["register_B_per_cycle_sm", "logical_B_per_cycle_sm"],
    ),
)
reg = both("gpu{}.regs.csv")
assert len(reg) == 2 * 6 * 6 * 31
for g in [0, 1]:
    logs = (root / f"gpu{g}.regs.log").read_text()
    assert logs.count("wrong=0/65536") == 6 and logs.count("data_checks_ok=1") == 6
    audit[f"regs{g}"] = {"types": 6, "checks_per_op": 65536, "bad": 0}
for x in reg:
    x["mnemonic"] = ["maxabs", "maxabs_nan", "ue8m0x2", "e2m3x2", "e3m2x2", "rs_e2m1x4"][
        int(x["op"])
    ]
    if x["test"] == "overlap":
        a, b, c = [int(x[s + "hi"]) - int(x[s + "lo"]) for s in ["", "aux_", "mixed_"]]
        assert min(a, b, c) > 0 and math.isclose(
            float(x["eta"]), (a + b - c) / min(a, b), abs_tol=1e-6
        )
save(
    "summary_regs.csv",
    summary(
        [x for x in reg if x["test"] == "micro"],
        ["gpu", "mnemonic", "warps", "ilp"],
        ["cycles_per_step", "lane_ptx_per_sm_cycle"],
    ),
)
save(
    "summary_overlap.csv",
    summary([x for x in reg if x["test"] == "overlap"], ["gpu", "mnemonic"], ["eta"]),
)
tr = both("gpu{}.transfer.csv")
assert len(tr) == 2 * 42 * 4 * 63
save(
    "summary_transfer.csv",
    summary(
        tr,
        ["gpu", "group", "shape", "bits", "scenario", "k_count"],
        ["issue_cycles", "complete_cycles"],
    ),
)
motions = []
for (g, G, F, B, mode), r in group(tr, ["gpu", "group", "shape", "bits", "scenario"]).items():
    x = lambda b, key: [int(i[key]) for i in r if int(i["k_count"]) == b]
    issue = diff(x(1, "issue_cycles"), x(0, "issue_cycles"))
    delta = diff(x(1, "complete_cycles"), x(0, "complete_cycles"))
    step = diff(x(64, "complete_cycles"), x(16, "complete_cycles"), 48)
    src = [0, 4096, 2048, 512, 1024, 1024, 128][int(F)]
    dst = [0, 4096, 2048, 2048, 2048, 2048, 128][int(F)]
    motions.append(
        dict(
            gpu=g,
            group=G,
            shape=F,
            bits=B,
            scenario=mode,
            delta_issue1=median(issue),
            delta_complete1=median(delta),
            source_bytes_per_sm=src,
            destination_bytes_per_sm=dst,
            smem_span_B_per_cycle_sm=src / median(step),
            tmem_B_per_cycle_sm=dst / median(step),
            **measure(step, "cycles_per_instruction"),
        )
    )
save("summary_motion.csv", motions)
ipc = both("ipc/writer{}.csv")
rdma = both("rdma/gpu{}.gid1.csv")
assert len(ipc) == 1092 and len(rdma) == 2640
for x in ipc + rdma:
    assert int(x["word_errors"]) == 0
audit["ipc"] = {"samples": len(ipc), "word_errors": 0}
audit["rdma"] = {"samples": len(rdma), "word_errors": 0}
save(
    "ipc/summary.csv",
    summary(
        ipc,
        ["writer", "owner", "mode", "bytes", "reps"],
        ["gpu_us_per_transfer", "gpu_GBps", "host_batch_roundtrip_us", "owner_wait_us"],
    ),
)
save(
    "rdma/summary.csv",
    summary(
        rdma,
        ["gpu", "op", "source", "destination", "bytes_per_wr", "depth"],
        ["batch_us", "amortized_us", "payload_GBps"],
    ),
)
(root / "validation.json").write_text(json.dumps(audit, indent=2) + "\n")
print("passed", audit)
