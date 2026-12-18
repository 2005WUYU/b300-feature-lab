"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：工作表双射之外还需保证流的顺序、步号与浮点指令语义。
前因：CPU没有设备事件，也不能执行目标指令。
过程：用记录器替代设备调用，保留真实更新控制流，并核对离线机器码和模拟时间线。
后果：错误依赖、提前释放、重复发布及不一致的算术源码均可在设备实跑前发现。
"""
from contextlib import nullcontext
from pathlib import Path
import re
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

import b300_ipc_nvfp4 as ipc
import b300_optim as optim


def small_optimizer(log: Mock) -> optim.WireAdam:
    """背景：真实形状另由文件头检查。前因：主机无法为全片分配三份优化器状态。
    过程：保留573个参数和头梯度语义，每项缩到八个元素。后果：可执行完整的主机梯度检查与更新分支。
    """
    names = [optim.HEAD] + [f"prefix.{j}" for j in range(492)]
    names.extend(f"layers.{j}.mlp.experts.{proj}" for j in range(40) for proj in ("gate_up_proj", "down_proj"))
    params = [(k, torch.ones(8, dtype=torch.bfloat16)) for k in names]
    for _, p in params[1:]:
        p.grad = torch.ones_like(p)
    lib = log.lib
    lib.pack.return_value = lib.check_grad.return_value = 0
    lib.update_wire.return_value = lib.update_wire_range.return_value = 0
    host = torch.zeros((573, 8), dtype=torch.int64)
    buckets = [torch.ones(8), torch.ones(8)]
    return optim.WireAdam(lib, params, [], [], buckets, host, torch.empty_like(host), torch.arange(573, dtype=torch.int32),
                          torch.empty(1), torch.zeros(1), torch.tensor([4., 2.]), 2e-7)


def check_launch(log: Mock, opt: optim.WireAdam, push: ipc.AdamPush, events: list[Mock]) -> None:
    """背景：六段更新复用一次检查和同一学习率。前因：量化或直推漏等任一事件都会读到未完成的区间。
    过程：逐项对照调用顺序、事件身份、量化源和目标、复制地址、设备号与字节数。
    后果：确认最后一次等待独立于训练返回，每个段尾只放行本段。
    """
    order = ["lib.pack", "reduce", "reduce", "lib.check_grad", "reduce", "clip"]
    pos = 0
    for c, (start, count) in enumerate(opt.ranges.spans):
        launch = log.lib.update_wire_range.call_args_list[c].args
        assert launch == (opt.table.data_ptr(), opt.ranges.worklist.data_ptr(), start, count, opt.lr, 1, 101), "步号或地址错误"
        order += ["lib.update_wire_range", f"e{c}.record"]
        events[c].record.assert_called_once_with(log.train)
        if c:
            order += ["compute.wait_event"] + ["pack"] * 8 + [f"e{5+c}.record"]
            assert log.compute.wait_event.call_args_list[c-1].args == (events[c],), "量化未等本段更新"
            events[5+c].record.assert_called_once_with(log.compute)
        order += ["copy.wait_event", "dma"]
        assert log.copy.wait_event.call_args_list[c].args == (events[5+c if c else 0],), "直推未等前缀或量化"
        size = 905_973_760 if c else 1_266_391_552
        assert log.dma.call_args_list[c].args == (2**37 + pos, 6, 2**35 + pos, 2, size, 303), "直推方向或字节错误"
        pos += size
    order += ["e11.record", "train.synchronize"]
    assert pos == ipc.COMPACT_BYTES and [c[0] for c in log.mock_calls] == order, "跨流发射顺序错误"
    for i, call in enumerate(log.pack.call_args_list):
        up, down, lib, target = call.args
        prefix = f"layers.{i}.mlp.experts."
        assert up is push.weights[prefix + "gate_up_proj"] and down is push.weights[prefix + "down_proj"], "量化源错误"
        assert target is push.compact.layers[i] and lib is push.compact.layers[0].lib, "量化目标错误"
    events[11].record.assert_called_once_with(log.copy)
    push.join()
    log.train.wait_event.assert_called_once_with(events[11])
    assert push.next_chunk == 0 and log.train.synchronize.call_count == 2, "末段未接回训练流"


def check_flow(publications: type) -> None:
    """背景：流对象、事件及C入口只在测试中替换。前因：直接模拟分块算法无法发现控制流接错。
    过程：执行真实绑定、P3、P4与侧流发射路径，测试无效梯度、有效更新和默认串行。
    后果：零梯度与非有限值不写任何段，六段发完并同步后才推进步号和释放梯度。
    """
    log = Mock()
    opt = small_optimizer(log)
    log.train.cuda_stream, log.copy.cuda_stream = 101, 303
    events = [Mock() for _ in range(12)]
    for i, event in enumerate(events):
        log.attach_mock(event, f"e{i}")
    wire = Mock(is_cuda=True, nbytes=ipc.COMPACT_BYTES)
    wire.get_device.return_value, wire.data_ptr.return_value = 2, 2**35
    spans = [SimpleNamespace(offset=ipc.EXPERT_OFFSET + i*ipc.LAYER_NVFP4_BYTES, nbytes=ipc.LAYER_NVFP4_BYTES)
             for i in range(40)]
    compact = ipc.CompactWire(2, ipc.COMPACT_BYTES, ipc.NON_EXPERT_BYTES, ipc.EXPERT_OFFSET, [], spans,
                              wire, dict(opt.params[:493]), [Mock() for _ in range(40)], 2**37)
    tr = SimpleNamespace(mode="pipelined", chunk=8, compact=compact, compute=log.compute, copy=log.copy)
    driver = SimpleNamespace(cudaMemcpyPeerAsync=log.dma, cudaStream_t=int)
    pub = publications(True, False)
    dw = torch.ones(8)
    with patch.object(torch.cuda, "Event", side_effect=events), patch.object(torch.cuda, "stream", return_value=nullcontext()), \
            patch.object(torch.cuda, "current_stream", return_value=log.train), patch.object(dist, "all_reduce", log.reduce), \
            patch.object(ipc, "rt", driver), patch.object(ipc, "cuda_result"), patch.object(ipc, "pack_layer", log.pack), \
            patch.object(optim, "clip_gradients", log.clip):
        pub.attach(2, opt, tr, dict(opt.params))
        for value in (0., -1., float("nan"), float("inf")):
            opt.sums[0] = value
            try:
                optim.apply_wire(opt, 1, 2, dw)
            except AssertionError as error:
                assert "非有限" in str(error) and opt.step == 0, "错误的梯度门禁"
            else:
                raise AssertionError("无效梯度未被拒绝")
        assert not log.dma.called and not log.lib.update_wire_range.called, "检查失败后修改了权重"
        opt.sums[0] = 4.
        log.reset_mock()
        log.clip.return_value = 2.
        retained = []
        log.train.synchronize.side_effect = lambda: retained.append(all(p.grad is not None for _, p in opt.params[1:]))
        assert optim.apply_wire(opt, 1, 2, dw, grad_clip=1.) == (2., 2.), "统计量错误"
        assert retained == [True] and opt.step == 1 and all(p.grad is None for _, p in opt.params), "步数或梯度生存期错误"
        check_launch(log, opt, pub.push, events)
        log.train.synchronize.side_effect = None
        log.reset_mock()
        opt.lr = 1e-7
        for _, p in opt.params[1:]:
            p.grad = torch.ones_like(p)
        optim.apply_wire(opt, 1, 2, dw)
        launches = log.lib.update_wire_range.call_args_list
        assert opt.step == 2 and len(launches) == 6 and all(c.args[4:6] == (1e-7, 2) for c in launches), "次步学习率或步号错误"
        pub.push.join()
        other = small_optimizer(log)
        log.reset_mock()
        optim.apply_wire(other, 1, 2, dw)
        assert log.lib.update_wire.call_count == 1 and not log.lib.update_wire_range.called and other.step == 1, "默认入口改变"
    print("P3 rejection, grad clip, six P4 launches, 40 packs, six peer DMAs and event joins OK")


def check_trace() -> None:
    """背景：主机从训练切换到发布时，可有侧流工作跨越边界。前因：分窗口相加会遗漏跨边界操作。
    过程：在内存数据库写入交叠的量化与复制记录，复用采集器查询与断言。后果：六次更新与六次直推各计一次。
    """
    import trace_grpo as trace

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE NVTX_EVENTS(text,start,end);
        INSERT INTO NVTX_EVENTS VALUES('train',1,100),('ipc',101,200);
        CREATE TABLE StringIds(id,value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName,shortName,clusterX,graphNodeId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,bytes,copyKind);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId);
    """)
    for op, count in (("adam_wire_range", 6), ("pack_grad", 1), ("norm_sq", 1), ("quant_p1", 80), ("quant_p2", 80)):
        db.execute("INSERT INTO StringIds VALUES(?,?)", (op, op))
        stop = 110 if op.startswith("quant") else 95
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(5,?,?,?,1,0)", [(stop, op, op)] * count)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(80,130,?,10)", [(1266391552,)] + [(905973760,)] * 5)
    whole = trace.profile_stage(db, "train_ipc")
    train = trace.profile_stage(db, "train")["counts"]
    db.close()
    mesh = dict(fast_optim=True, publish_schedule="adam-chunk8", ep_nvfp4=True, compact_ipc="pipelined", ipc_chunk=8)
    trace.check_optimizer(mesh, train)
    trace.check_optimizer(dict(fast_optim=True), dict(pack_grad=1, norm_sq=1, adam_wire=1))
    sample = {key: 40 for key in trace.EP_KERNELS[:6]}
    sample.update(activate=0, gemv_mma=80)
    train.update(grouped_2sm=240, grouped_setup=240)
    info = dict(microbatches=1, trainer=dict(train_ipc=whole), sampler=dict(ipc=dict(counts={}, copies=[])))
    trace.check_experts(dict(mesh=mesh, generated=1, shard_bytes=ipc.COMPACT_BYTES), info, sample, train)
    assert whole["kernel_union_ns"] == 105 and not train.get("quant_p2"), "跨界时间线漏计"
    print("NVTX train+IPC crossing and serial/overlap launch counts OK")


def check_sources(root: Path, tree: Path, output: Path | None) -> None:
    """背景：原核必须继续独立存在。前因：重复的写回循环可能在维护时偏离。
    过程：剔除定位语句后逐字比较两个核，核对原P3及导出入口，检查离线编译产物。
    后果：浮点顺序、短尾或原始路径被改写时直接报错。
    """
    path = Path("01_kernels_cute_ptx/optim_b300.cu")
    cu = (tree / path).read_text()
    serial = cu.partition("__global__ void adam_wire(")[2].partition("\n}")[0].partition("{\n")[2]
    chunked = cu.partition("__global__ void adam_wire_range(")[2].partition("\n}")[0].partition("{\n")[2]
    a = serial.index("    const Param p")
    b = chunked.index("    const int2 tile")
    assert serial[:a] == chunked[:b] and serial[serial.index("    #pragma"):] == chunked[chunked.index("    #pragma"):], "偏差修正或更新实现偏离原核"
    assert "tile = worklist[blockIdx.x]" in chunked and "table[tile.x]" in chunked and "tile.y * span" in chunked, "分块定位错误"
    assert "worklist + start_tile, lr, number" in cu and "p.begin" not in chunked, "范围起点或局部寻址错误"
    if output is None:
        return
    assert (output / "optim_b300.cu").read_text() == cu, "交付源码与补丁不一致"
    old = (root / path).read_text()
    assert cu.startswith(old.partition("}  // namespace optim")[0]), "P3或原始更新核被修改"
    assert old[old.index('extern "C" int pack('):] in cu, "原C入口改变"
    py = Path("02_whitebox_engine/b300_optim.py")
    before = (root / py).read_text().partition("def apply_wire(")[2].partition("    step = opt.step + 1")[0]
    after = (tree / py).read_text().partition("def apply_wire(")[2].partition("    step = opt.step + 1")[0]
    assert before and before == after, "P3梯度检查、通信或裁剪被改动"
    log = (output / "ptxas.log").read_text()
    assert log.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads") == 4, "栈帧或溢出不为零"
    assert log.count("for 'sm_103a'") == 4 and "adam_wire_range" in log, "机器码目标或核数有误"
    check_binary(output)


def check_binary(output: Path) -> None:
    """背景：相同源码在不同寄存器调度下的指令可能交错。前因：离线检查不能把调度差异视为数值证据。
    过程：核对导出符号和机器码，分开比较算术及舍入指令，确认无局部访存。
    后果：列出独立指令交换，逐字节数值验收仍由设备回放完成。
    """
    so = output / "optim_b300.so"
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", so], text=True)
    assert all(f" T {k}\n" in symbols for k in ("update_wire", "update_wire_range", "pack", "check_grad")), "缺少导出符号"
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", so], text=True, cwd=output)
    assert set(re.findall(r"arch = (\w+)", sass)) == {"sm_103a"}, "动态库机器码架构错误"
    math = []
    for section in sass.split("Function : ")[1:]:
        if "adam_wire" not in section.partition("\n")[0]:
            continue
        lines = re.findall(r"/\*[a-f0-9]+\*/\s+([^;]+);", section)
        assert "LDG.E.ENL2.256" in section and "STG.E.ENL2.256" in section, "缺少向量访存"
        assert not re.search(r"\b(?:LDL|STL)\b", section), "存在局部读写"
        math.append([s.strip().replace(".reuse", "") for s in lines if re.sub(r"^@!?\w+\s+", "", s.strip()).startswith(("F", "MUFU"))])
    assert len(math) == 2 and len(math[0]) == len(math[1]) > 0, "浮点指令数量不一致"
    delta = [i for i, (a, b) in enumerate(zip(*math, strict=True)) if a != b]
    if delta:
        i, j = delta
        assert j == i+1 and math[0][i:j+1] == math[1][i:j+1][::-1], "算术指令或操作数不一致"
        assert set(math[0][i:j+1]) == {"F2F.BF16.F32 R7, R35", "MUFU.RSQ R17, R34"}, "非独立指令发生重排"
    print(f"sm_103a, zero stack/spill, {len(math[0])} floating instructions, independent reorder at {delta}")
