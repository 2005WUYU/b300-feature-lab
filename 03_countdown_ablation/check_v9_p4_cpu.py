"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：P4的六段工作表、传输地址和实际发布号必须一致。
前因：块数相等仍可能重块、漏尾或混用批号。
过程：只读真实文件头，复用分片及布局代码，逐块反演并模拟八卡发布。
后果：CPU检查覆盖四套分片、流依赖、跳步、命令行及源码门禁，无需设备。
"""
import argparse
import ast
from collections import Counter
from datetime import timedelta
import json
import mmap
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import time
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STAGED = (HERE / "tree").is_dir()
ROOT = HERE.parents[2] if STAGED else HERE.parent
TREE = HERE / "tree" if STAGED else ROOT
if STAGED:
    os.environ["TMPDIR"] = os.environ["XDG_CACHE_HOME"] = str(HERE)
DIRS = ("01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation")
sys.path[:0] = [str(base / name) for base in (TREE, ROOT) for name in DIRS]

import numpy as np
from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from ablation import MOE, TP
import b300_optim as optim
import b300_ipc_nvfp4 as ipc
from b300_fast_verify import FastVerifier
from b300_tp import PREFIX, read_mesh_part
import check_readability_gate as gate
import countdown_options as options
from check_v9_p4_flow import check_flow, check_sources, check_trace

# 设备模型的导入会加载推理扩展，CPU检查只用布局及发布控制逻辑。
with patch.dict(sys.modules, {"b300_mesh": Mock()}):
    import b300_nvfp4_sync as nvfp4
    from countdown_publish import Publications


def model_parts() -> list[dict[str, torch.Tensor]]:
    """背景：35B文本分片来自693个键。前因：伪造参数尺寸会漏掉真实短尾与按层轮转的共享专家。
    过程：从本地安全张量头构造无存储的同形张量并调用原切片函数。后果：四套参数名、尺寸和精度均有真实来源。
    """
    folder = ROOT / ".lab/models" / Path(MOE).name
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    parts = [{} for _ in range(TP)]
    seen = set()
    for filename in sorted(set(index.values())):
        with safe_open(folder / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if not key.startswith(PREFIX) and key != optim.HEAD:
                    continue
                assert key not in seen and index[key] == filename, "文本参数重复或文件名不匹配"
                seen.add(key)
                info = shard.get_slice(key)
                dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[info.get_dtype()]
                value = torch.empty(info.get_shape(), dtype=dtype, device="meta")
                header = SimpleNamespace(get_slice=Mock(return_value=value), get_tensor=Mock(return_value=value))
                for rank, weights in enumerate(parts):
                    part = read_mesh_part(header, key, rank)
                    if part is not None:
                        weights[key.removeprefix(PREFIX)] = part
    assert len(seen) == 693 and all(len(w) == 573 for w in parts), "文本切片数量不符"
    return parts


def check_layout(weights: dict[str, torch.Tensor], rank: int) -> ipc.CompactWire:
    """背景：压缩区包含493个原精度视图及240个专家子视图。前因：只核对总长度无法发现偏移错误。
    过程：用匿名稀疏映射绑定真实视图，检查清零边界、地址、对齐、长度与覆盖。后果：无需物化整片内容。
    """
    compact = ipc.build_compact_layout(weights, rank)
    assert compact.total_bytes == ipc.COMPACT_BYTES == 5_796_260_352, "整片长度错误"
    pad, first = compact.non_expert_bytes, compact.expert_offset
    assert (pad, first) == (1_266_391_456, 1_266_391_552), "前缀长度或对齐错误"
    wire = torch.frombuffer(mmap.mmap(-1, compact.total_bytes), dtype=torch.uint8)
    wire[pad - 1:first + 1].fill_(99)
    ipc.bind_compact_views(compact, wire, None)
    assert wire[pad - 1:first + 1].tolist() == [99] + [0] * 96 + [99], "零填充越界或未清零"
    assert set(compact.weights) == {k for k in weights if ".mlp.experts." not in k}, "前缀键集合错误"
    base, pos = wire.data_ptr(), 0
    for spec in compact.specs:
        x = compact.weights[spec.name]
        assert spec.offset == pos == x.data_ptr() - base and x.nbytes == weights[spec.name].nbytes, "前缀地址错误"
        assert pos % (16 if x.nbytes == 16 else 32) == 0 and x.dtype == weights[spec.name].dtype, "前缀精度或对齐错误"
        pos += x.nbytes
    assert pos == pad and len(compact.weights) == 493, "非专家参数遗漏"
    pos = first
    for layer, (span, data) in enumerate(zip(compact.spans, compact.layers, strict=True)):
        assert span.layer == layer and span.offset == pos and span.nbytes == 113_246_720, "专家层跨度错误"
        views = [t for q in (data.gate_up, data.down) for t in (q.fp4, q.sf, q.gain)]
        lengths = (67108864, 8388608, 256, 33554432, 4194304, 256)
        for addr, view, size in zip(span.offsets, views, lengths, strict=True):
            assert addr == pos == view.data_ptr() - base and pos % 256 == 0 and view.nbytes == size, "专家子段错误"
            pos += size
        if layer % 8 == 7:
            assert pos == first + (layer // 8 + 1) * 905_973_760, "八层传输端点错位"
    assert pos == ipc.COMPACT_BYTES, "专家末段未覆盖分片末尾"
    return compact


def check_tiles(weights: dict[str, torch.Tensor], rank: int) -> None:
    """背景：原核依据全局块号减参数起点寻址。前因：压缩顺序和字典顺序不同。
    过程：独立重建原始块表，逐块反演并计数，确认局部界限、短尾及整段参数集合。
    后果：原始与分段顺序在每个参数的每个局部分块上一一对应。
    """
    compact = check_layout(weights, rank)
    names = sorted(weights, key=lambda k: (weights[k].nbytes % 32, k))
    params = [(k, weights[k]) for k in names]
    sizes = np.array([p.numel() for _, p in params], dtype=np.int64)
    assert sizes.sum() == 8_686_255_328 and optim.TILE == 16384, "模型元素数或块宽改变"
    tiles = (sizes + 16383) // 16384
    begin = tiles.cumsum() - tiles
    ids = np.repeat(np.arange(573, dtype=np.int32), tiles)
    work, spans = optim.wire_worklist(params, compact.weights)
    assert work.dtype == np.int32 and work.flags.c_contiguous and work.shape == (len(ids), 2), "工作表格式错误"
    assert len(ids) == 530371 and len(spans) == 6, "全局块数或段数错误"
    pid, local = work[:, 0], work[:, 1]
    assert np.all((pid >= 0) & (pid < 573)) and np.all((local >= 0) & (local < tiles[pid])), "参数号或局部块越界"
    original = begin[pid] + local
    assert np.array_equal(ids[original], pid) and np.all(np.bincount(original, minlength=len(ids)) == 1), "全局块重漏"
    width = np.minimum(16384, sizes[pid] - 16384 * local)
    assert np.array_equal(np.bincount(pid, weights=width), sizes), "分块有效元素数不符"
    tails = Counter(params[i][1].dtype for i in pid[width == 8])
    assert tails == {torch.float32: 30, torch.bfloat16: 30}, "八元素衰减或偏置遗漏"
    assert np.all((width == 8) | (width % 16 == 0)), "出现未处理的向量尾部"
    cursor = 0
    for c, (start, count) in enumerate(spans):
        assert start == cursor and count == (38851 if c == 0 else 98304), "段界错误"
        expected = list(compact.weights) if c == 0 else [
            f"layers.{j}.mlp.experts.{proj}" for j in range(8*c - 8, 8*c) for proj in ("gate_up_proj", "down_proj")]
        seq = pid[start:start + count]
        assert [names[i] for i in seq[local[start:start + count] == 0]] == expected, "段内参数次序错误"
        assert set(names[i] for i in np.unique(seq)) == set(expected), "跨段参数混入"
        cursor += count
    assert cursor == len(ids), "末段没有覆盖尾部"
    print(f"TP{rank} 573 params, {len(ids)} unique tiles, {sum(tails.values())} short tails, {compact.total_bytes} bytes")


def verifier(wire: torch.Tensor, limit: int) -> FastVerifier:
    """背景：快验在构造时申请设备密钥。前因：CPU测试只需真实的序号保护和结果校验。
    过程：提供CPU缓冲和空计算入口并保留原始检查函数。后果：重复或跳号仍会由生产逻辑拒绝。
    """
    checker = object.__new__(FastVerifier)
    checker.torch, checker.dist, checker.stream = Mock(), Mock(), Mock(cuda_stream=7)
    checker.torch.cuda.current_stream.return_value = checker.stream
    checker.torch.cuda.is_current_stream_capturing.return_value = False
    checker.keys, checker.seq = torch.empty((limit, 1), dtype=torch.uint8), 0
    checker.result = checker.partial = torch.zeros(8, dtype=torch.int64)
    checker.wire, checker.rank, checker.call = wire, 0, Mock(return_value=0)
    return checker


def check_publications(overlap: bool, skip: bool, fast: bool) -> None:
    """背景：训练版本取决于更新，快验序号取决于实际传输。前因：连续跳步和末批跳步容易误增序号。
    过程：模拟八张卡的真实上报和发布分支，检查每批量化、等待、整片核验与快验调用。
    后果：跳过时不消耗密钥或继承上一批的计时，同分重发仍使用连续新序号。
    """
    changes = [0, 0, 1, 0, 1, 1, 0, 0]
    wire = torch.zeros(1, dtype=torch.uint8)
    states = [Publications(overlap, skip) for _ in range(8)]
    transfers = []
    for rank, state in enumerate(states):
        compact = SimpleNamespace(wire=wire, source=77, layers=[Mock()], verify_ms=1.0)
        checker = verifier(wire, len(changes)) if fast else None
        transfers.append(nvfp4.Transfer("pipelined", 8, compact, Mock(), Mock(), [], checker=checker))
        if rank < TP and overlap:
            state.push = Mock(next_chunk=0)
    old, count = 0, 0
    for changed in changes:
        new = old + changed
        rows = [[old, count, changed, new]] * 4 + [[old, count, -1, old]] * 4
        send = bool(changed or not skip)
        count += int(send)
        for rank, (state, tr) in enumerate(zip(states, transfers, strict=True)):
            stats = dict(updated=bool(changed), optimizer_step=new) if rank < 4 else None
            tr.compact.verify_ms = tr.digest_ms = 9.0
            with patch.object(dist, "all_gather_single") as gather, patch.object(dist, "barrier") as barrier, \
                    patch.object(torch.cuda, "synchronize"), patch.object(nvfp4, "verify_compact") as full, \
                    patch.object(nvfp4, "publish_compact_nvfp4", return_value=0.) as serial:
                gather.side_effect = lambda dst, src: dst.copy_(torch.tensor(rows))
                start = time.perf_counter()
                sent, elapsed, end = state.finish(rank, 77, wire, {}, tr, True, stats, start, False)
                assert gather.call_count == int(skip or overlap), "版本通信开关错误"
                if skip or overlap:
                    assert gather.call_args.args[1].tolist() == [rows[rank]] and state.version == new, "八卡版本分歧"
                assert sent == send and state.count == count and 0 <= elapsed <= (end - start) * 1000, "计时或发布号错"
                assert serial.call_count == int(send and not (overlap and changed)), "同分批重发路径错误"
                assert full.call_count == int(send and not fast), "整片核验次数错误"
                if overlap and changed:
                    barrier.assert_called_once()
                if not send:
                    assert tr.compact.verify_ms == tr.digest_ms == 0 and elapsed == (end - start) * 1000, "跳步计时残留"
                if fast:
                    assert tr.checker.seq == tr.checker.call.call_count == count, "快验跳号或重复"
                if state.push is not None:
                    assert state.push.join.call_count == new, "跳步误等旧事件"
        old = new
    print(f"8 ranks overlap={overlap} skip={skip} fast={fast} updates={old} publications={count}")


def check_disagreement() -> None:
    """背景：采样端也可能持有错误版本。前因：只检查训练卡标记无法发现这种分歧。
    过程：分别污染八卡报告的每个字段。后果：全部异常均须被拒绝。
    """
    wire = torch.zeros(1)
    state = Publications(True, True)
    for i in range(8):
        for j in range(4):
            rows = torch.tensor([[0, 0, 0, 0]] * 4 + [[0, 0, -1, 0]] * 4)
            rows[i, j] += 1
            with patch.object(dist, "all_gather_single", side_effect=lambda dst, src: dst.copy_(rows)):
                try:
                    state.agree(wire, None)
                except AssertionError:
                    continue
                raise AssertionError(f"第{i}卡第{j}列报告错误未检出")


def gloo_worker(rank: int, store: str) -> None:
    """背景：单进程记录器不检查集合通信的输入形状。前因：各后端要求按首维拼接时每片同形。
    过程：八个CPU进程交换真实版本表，记录直推等待、屏障及核验顺序，再注入单卡分歧。
    后果：任何进程走错分支、复用旧事件或误读发布序号都会失败。
    """
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=8, timeout=timedelta(seconds=30))
    try:
        wire = torch.zeros(1, dtype=torch.uint8)
        tr = SimpleNamespace(compact=SimpleNamespace(wire=wire, source=77), digest_ms=0.)
        log = Mock()
        state = Publications(True, True, push=log.push if rank < TP else None)
        log.push.next_chunk = 0
        log.barrier.side_effect = dist.barrier
        with patch.object(dist, "barrier", log.barrier), patch.object(torch.cuda, "synchronize", log.sync), \
                patch.object(nvfp4, "verify", log.verify):
            for change in (0, 1, 1, 0, 0, 1, 0):
                log.reset_mock()
                step = state.version + change
                stats = dict(updated=bool(change), optimizer_step=step) if rank < TP else None
                sent, _, _ = state.finish(rank, 77, wire, {}, tr, True, stats, time.perf_counter(), False)
                expected = (["push.join"] if rank < TP else []) + ["barrier", "sync", "verify"]
                assert [c[0] for c in log.mock_calls] == (expected if change else []), "发送端等待、会合与核验顺序错误"
                assert sent == bool(change) and state.count == state.version == step, "八卡真实通信发布数错误"
        for bad in (0, 3, 4, 7):
            state.count = 3 + int(rank == bad)
            try:
                state.agree(wire, dict(updated=False, optimizer_step=3) if rank < TP else None)
            except AssertionError:
                continue
            raise AssertionError("未拒绝实际进程中的发布号分歧")
    finally:
        dist.destroy_process_group()


def check_flags() -> None:
    """背景：跳步和重叠可分别启用。前因：错误依赖必须在初始化前失败。
    过程：解析默认值、有效组合并逐项撤掉前置条件。后果：可检出静默降级与采集参数丢失。
    """
    cli = argparse.ArgumentParser()
    options.arguments(cli, 2e-7)
    nvfp4.arguments(cli)
    base = cli.parse_args([])
    assert not base.skip_unchanged and base.publish_schedule == "serial" and not options.publish_flags(base), "默认路径改变"
    flags = ["--skip-unchanged", "--publish-schedule", "adam-chunk8"]
    args = cli.parse_args(flags + ["--fast-optim", "--ep-nvfp4", "--compact-ipc", "pipelined", "--ipc-chunk", "8"])
    assert options.publish_flags(args) == flags, "采集开关透传错误"
    for key, bad in (("fast_optim", False), ("ep_nvfp4", False), ("compact_ipc", "bulk"), ("ipc_chunk", 4)):
        invalid = argparse.Namespace()
        vars(invalid).update(vars(args))
        vars(invalid)[key] = bad
        try:
            options.publish_flags(invalid)
        except AssertionError:
            continue
        raise AssertionError(f"缺少{key}仍通过")


def check_gate() -> None:
    """背景：暂存目录被仓库忽略。前因：只跑根目录入口看不到新文件。
    过程：逐个调用仓库门禁的源码、深度和行数检查。后果：测试脚本及说明也参与自检。
    """
    files = [TREE / DIRS[0] / "optim_b300.cu"]
    files += [TREE / DIRS[1] / (k + ".py") for k in ("b300_optim", "b300_ipc_nvfp4", "b300_nvfp4_sync")]
    files += [TREE / DIRS[2] / (k + ".py") for k in ("countdown_loop", "countdown_options", "countdown_publish",
                                                      "grpo_log", "trace_grpo", "check_v9_p4_cpu", "check_v9_p4_flow")]
    if STAGED:
        files.extend([HERE / "optim_b300.cu", HERE / "DESIGN.md", Path(__file__)])
        assert set(TREE.glob("*/*.py")) | set(TREE.glob("*/*.cu")) <= set(files), "暂存文件未纳入检查"
    problems = []
    for path in files:
        text = path.read_text()
        if path.suffix == ".md":
            assert all(line == line.rstrip() for line in text.splitlines()), "设计文档行末有多余空白"
            continue
        assert len(text.splitlines()) <= gate.MAX_FILE and "【建议Review阅读顺序第" in text.splitlines()[0], f"{path}文件头或行数错误"
        findings = gate.check_cuda(text) if path.suffix == ".cu" else gate.check_python(text) + gate.check_depth(ast.parse(text))
        problems.extend((path.name, n, why) for n, why in findings)
    assert not problems, f"可读性门禁违规{problems}"
    print(f"readability {len(files)} files, 0 violations")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU测试需要启用断言")
    check_gate()
    check_flags()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp, patch.dict(os.environ, {"GLOO_SOCKET_IFNAME": "lo"}):
        mp.start_processes(gloo_worker, args=((Path(temp) / "rendezvous").as_uri(),), nprocs=8, start_method="fork")
    print("Gloo 8 ranks, 7 batches, 4 disagreement cases OK")
    with patch.object(torch.cuda, "is_available", return_value=False):
        for rank, weights in enumerate(model_parts()):
            check_tiles(weights, rank)
        check_flow(Publications)
        with patch.dict(sys.modules, {"b300_nvfp4_sync": nvfp4}):
            check_trace()
    for overlap in (False, True):
        for skip in (False, True):
            for fast in (False, True):
                check_publications(overlap, skip, fast)
    check_disagreement()
    check_sources(ROOT, TREE, HERE if STAGED else None)
    print("V9-P1 CPU PASS")
