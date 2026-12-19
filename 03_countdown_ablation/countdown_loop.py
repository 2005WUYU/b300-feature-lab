"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：4张训练卡和4张采样卡分别持有4B的TP4或35B的TP4和EP4分片，每题8条回答。
前因：单轮训练不能证明下一轮采样实际读到了新参数，训练奖励也无法替代独立测试。
过程：按提示长度分批，图采样后回传有效词，单步更新并同步，按相同索引做前后贪心评估。
后果：保留时延、漂移、更新次数及轨迹。可选导出训练权重，源模型只读。
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist

from ablation import MOE, TP
from grpo_log import BATCH, mesh_info, provenance, record_eval, schedule, summarize
from b300_checkpoint import Checkpoints
from b300_rl import learning_rate
from b300_infer import load_text
from b300_attention import MODES as ATTENTIONS, create as create_attention
from b300_fusion import MODES as FUSIONS, create as create_fusion
from b300_ep_grad import bind_grad
from b300_grpo_head import bind_grpo_head
import b300_decode
import b300_nvfp4_sync as nvfp4
from b300_norm_grad import bind_train_norm
from b300_peer import MODES as PEER_MODES, decode_peer
from b300_train_ar import create_train_ar
from b300_mesh import Mesh, check_replicas
from b300_mlp import create, repack
from b300_linear import MODES, Projections, create_projections, keys, verify_refresh
from b300_linear import refresh as refresh_projections
from b300_micro_rl import TIMEOUT, WORLD, compare_ipc, local_group, open_pair
from b300_prefill import forward, prepare
from b300_rollout import capture, rollout
from b300_tp import partition, switch_buffer
from b300_train import optimizer_tp, train_tp
import countdown_options
from countdown_publish import Publications
from countdown_data import batches, judge, prompt_batch
from countdown_step import GROUP, LEARNING_RATE
from prepare_assets import LAB, check_storage

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B和35B的4+4常驻Countdown与GSM8K训练与独立贪心评估")
    countdown_options.arguments(parser, LEARNING_RATE)
    parser.add_argument("--multimem", action="store_true", help="仅在单步解码残差上使用NVSwitch多播归约")
    parser.add_argument("--projections", choices=("off", *MODES), default="off", help="200个大投影的训推规则")
    parser.add_argument("--backend", choices=("cute", "native"), default="cute")
    parser.add_argument("--trace-group", action="store_true", help="同步采集四个采样进程的时间线")
    parser.add_argument("--trace-batch", type=int, default=0, help="仅用于trace_grpo.py对指定训练批做单次采集")
    parser.add_argument("--reuse-pack", action="store_true", help="相同采样激活的两路或三路投影共用一次打包")
    parser.add_argument("--pow2-activation", action="store_true", help="只将激活全局增益上取整为2的幂")
    parser.add_argument("--tis", action="store_true", help="将训练与采样概率比裁剪至0.5至2.0并停止梯度")
    parser.add_argument("--mlp-step", type=int, choices=(0, 64, 96), default=0, help="0为BF16，64和96仅替换采样MLP")
    parser.add_argument("--fused-pack", action="store_true", help="仅对NVFP4前向使用256位读取融合打包")
    parser.add_argument("--decode-pack", choices=("plain", "split", "grid"), default="plain", help="64行解码打包，分别为原路径、双核和协作单核")
    parser.add_argument("--join-gate-up", action="store_true", help="解码合并gate和up投影，分块写回")
    parser.add_argument("--inline-gain", action="store_true", help="解码在投影写回时合并全局增益")
    parser.add_argument("--prefill", choices=("eager", "graph", "shared"), default="eager",
                        help="训练采样提示使用逐层发射、全批图或每题一行图。缩批会改变浮点结果")
    parser.add_argument("--batch-repack", action="store_true", help="IPC后批量原位刷新96个采样权重")
    parser.add_argument("--gate-first", action="store_true", help="仅采样预填充时将连续输出门放在乘法左侧")
    parser.add_argument("--prefill-attention", choices=ATTENTIONS, default="sdpa", help="仅采样侧多词因果注意力")
    parser.add_argument("--fusion", choices=FUSIONS, default="off", help="35B采样侧的残差、头部和线性门控融合")
    b300_decode.arguments(parser)
    nvfp4.arguments(parser)
    parser.add_argument("--decode-reduce", choices=PEER_MODES, default="nccl",
                        help="35B单步归约。单播、多播与融合版均为本机实验，须通过组内自检")
    parser.add_argument("--parallel-shared", action="store_true", help="35B采样及快速训练侧用独立流计算共享专家")
    parser.add_argument("--route", choices=("warp", "hist"), default="warp", help="35B采样的Top8实现")
    parser.add_argument("--transport", choices=("nccl", "mc", "hybrid"), default="nccl", help="35B采样两处残差归约")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启动且启用断言")
    countdown_options.validate(args)
    countdown_options.validate_engine(args)
    sparse = args.model == MOE
    assert not nvfp4.flags(args) or sparse and not args.compare_ipc, "压缩专家限35B，交替计时使用独立脚本"
    args.direct_ipc = args.direct_ipc or args.compact_ipc != "off"
    local_pack = args.ep_nvfp4 and args.compact_ipc == "off"
    assert sparse or not b300_decode.flags(args), "融合解码仅支持35B"
    assert not sparse or args.projections == "off" and not args.mlp_step and not args.multimem, "35B使用独立的专家与归约选项"
    assert sparse or not args.direct_ipc, "直接导出仅为35B配置"
    assert not args.compare_ipc or args.direct_ipc, "交替计时需要启用直接导出"
    assert args.decode_reduce == "nccl" or sparse and args.transport != "mc", "解码必须选择唯一的归约实现"
    assert sparse or not args.parallel_shared, "共享专家并行只支持35B"
    assert sparse or not (args.fast_optim or args.fast_moe), "融合更新与路由梯度仅支持35B"
    assert sparse or not args.train_norm, "训练归一化只支持35B"
    assert sparse or args.fusion == "off", "逐元素融合只支持35B采样"
    assert sparse or args.route == "warp" and args.transport == "nccl", "仅35B支持专家采样选项"
    check_storage(LAB / "runs", 3 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and rank == int(os.environ["RANK"]), "4+4需要单机8进程"
    if args.trace_batch and (rank in (0, TP) or args.trace_group and rank >= TP):
        # 分析器已注入本进程，避免编译和反汇编子进程继承注入库。
        os.environ.pop("LD_PRELOAD", None)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(args.seed + rank)
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    graphs = {}
    try:
        group = local_group(rank)
        training = rank < TP
        plan, trainer, transfer = None, None, None
        if sparse:
            pairs = [dist.new_group([i, i + 1], timeout=TIMEOUT) for i in (0, 2)]
            cfg, weights, wire, mesh, source, transfer = nvfp4.open_mesh(args, rank, group)
            if training:
                mesh.training, mesh.pair = True, pairs[rank // 2]
                if args.train_norm: mesh.learn_norm = bind_train_norm()
                if args.fast_moe:
                    mesh.grad = bind_grad()
                    if args.parallel_shared: mesh.side = torch.cuda.Stream()
                if args.fast_grpo_head: mesh.head_lib = bind_grpo_head()
                if args.train_allreduce != "off": mesh.train_ar = create_train_ar(group, args.train_allreduce)
                trainer = mesh
            else:
                mesh.route, mesh.method, mesh.fusion = args.route, args.transport, create_fusion(args.fusion)
                mesh.decode, mesh.peer = b300_decode.build(args), decode_peer(group, args.decode_reduce)
                if args.parallel_shared: mesh.side = torch.cuda.Stream()
                plan = mesh
        else:
            cfg, full = load_text(args.model_dir, device)
            weights, wire = partition(full, group.rank())
            del full
        cfg.update(capacity=args.capacity, temperature=args.temperature)
        train_temp = args.temperature if args.match_temperature else 1.0
        checkpoints = Checkpoints(args) if training and args.save_dir is not None else None
        scheduled = args.lr_schedule != "constant" or args.warmup_updates > 0
        publications = Publications(args.publish_schedule == "adam-chunk8", args.skip_unchanged)
        completed, pending, batch_id = 0, [], 0
        if training:
            optimizer = optimizer_tp(weights, args.lr, args.fast_optim)
            if publications.overlap:
                publications.attach(rank, optimizer, transfer, weights)
        else:
            cfg.update(prefill_attention=create_attention(args.prefill_attention), gate_first=args.gate_first)
        if rank == 0:
            from transformers import AutoTokenizer
            folder = Path(tempfile.mkdtemp(prefix="35b-loop-" if sparse else "4b-loop-", dir=LAB / "runs"))
            print(folder, flush=True)
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
            records, version = [], 0
            start_info = provenance(folder, args.model, args.task)
            start_info.update(prefill_attention=args.prefill_attention, gate_first=args.gate_first)
            jobs = schedule(batches(args, tokenizer), records, args)
        if args.projections != "off":
            keys(weights)
            if not training:
                plan = create_projections(args.projections, args.backend, False, args.pow2_activation)
                plan.reuse = args.reuse_pack
            elif args.projections != "sampler":
                trainer = create_projections(args.projections, args.backend, True, args.pow2_activation)
                trainer.seed = args.seed
        if not training and args.mlp_step:
            plan = create(args.mlp_step, args.fused_pack, args.decode_pack, args.join_gate_up, args.inline_gain, args.batch_repack)
        local = trainer if training else plan
        engine = local.engine if isinstance(local, Projections) else None if isinstance(local, Mesh) else local
        if engine is not None:
            print(f"rank={rank} {engine.directory}", flush=True)
        switch = switch_buffer(group) if not training and args.multimem else None
        warmed, prefills = set(), {}
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if not args.direct_ipc and not args.ep_nvfp4:
            source = open_pair(rank, device, wire.nbytes)
        nvfp4.update(rank, source, wire, weights, transfer, args.direct_ipc)
        if local_pack:
            nvfp4.repack(transfer)
        if args.compare_ipc:
            timings_ipc = compare_ipc(rank, source, wire)
            if rank == 0:
                start_info["ipc_pairs_ms"] = timings_ipc
        if isinstance(plan, Projections):
            refresh_projections(plan, weights)
            verify_refresh(plan, weights)
        elif plan is not None and not sparse:
            repack(plan, weights)
        while True:
            item = next(jobs, ("end", [])) if rank == 0 else ("end", [])
            prompt, greedy = prompt_batch(rank, item)
            if prompt is None:
                break
            if not training and greedy not in graphs:
                graphs[greedy] = capture(prompt, weights, cfg, group, greedy, plan, switch)
            width = prompt.size(1)
            setup_ms = 0.0
            if not training and (greedy, width) not in warmed:
                torch.cuda.synchronize()
                start = time.perf_counter()
                target = graphs[greedy].cache
                # GSM8K有上百种长度，全批图各自保存大块专家临时区，长尾使用同批量的逐层预填充。
                cache_full = args.task == "gsm8k" and args.prefill == "graph" and len(prefills) >= 32
                if not greedy and args.prefill != "eager" and not cache_full:
                    copies = GROUP if args.prefill == "shared" else 1
                    prefills[width] = prepare(prompt, weights, cfg, group, target, plan, copies)
                else:
                    with torch.no_grad():
                        forward(prompt, weights, cfg, group, target, plan=plan)
                torch.cuda.synchronize()
                setup_ms = (time.perf_counter() - start) * 1000
                warmed.add((greedy, width))
            dist.barrier()
            torch.cuda.synchronize()
            batch_id += int(not greedy)
            trace = not greedy and args.trace_batch == batch_id and (rank in (0, TP) or args.trace_group and rank >= TP)
            if trace:
                torch.cuda.profiler.start()
                torch.cuda.nvtx.range_push("rollout")
            start_ns = time.monotonic_ns()
            start = time.perf_counter()
            if training:
                words = prompt.new_empty((BATCH, args.response))  # [B,S | 64,32至384 | int64 | 回答编号]
                logp = torch.empty_like(words, dtype=torch.float32)  # [B,S | 64,32至384 | fp32 | 对数概率]
            else:
                pre = None if greedy else prefills.get(width)
                words, logp = rollout(graphs[greedy], prompt, weights, cfg, group, args.response, greedy, events, pre)
            dist.broadcast(words, TP)
            dist.broadcast(logp, TP)
            torch.cuda.synchronize()
            generated = time.perf_counter()
            if trace:
                torch.cuda.nvtx.range_pop()
            timings = torch.zeros(3, dtype=torch.float32, device=device)
            if rank == TP:
                timings[0] = events[0].elapsed_time(events[1])
                timings[1] = events[1].elapsed_time(events[2])
                timings[2] = setup_ms
            dist.broadcast(timings, TP)
            if rank == 0:
                items, lengths, adv = judge(tokenizer, words, item[1], greedy, cfg["eos_token_id"], args.task, args.adv_mode)
                prefill_ms, decode_ms, setup_ms = timings.tolist()
                row = dict(phase=item[0], items=items, version=version, setup_ms=setup_ms, prefill_ms=prefill_ms,
                           decode_ms=decode_ms, rollout_ms=(generated - start) * 1000,
                           width=prompt.size(1), reward=sum(x["reward"] for x in items) / len(items))
            if not greedy:
                stats, trained = None, time.perf_counter()
                if publications.overlap:
                    # 八卡均已广播词号和概率并同步本卡，确认所有采样流退出后才允许P4改写远端。
                    dist.barrier()
                if training:
                    if rank != 0:
                        lengths = torch.empty(BATCH, dtype=torch.long, device=device)
                        adv = torch.empty(BATCH, dtype=torch.float32, device=device)
                    dist.broadcast(lengths, 0, group=group)
                    dist.broadcast(adv, 0, group=group)
                    torch.cuda.synchronize()
                    scored = time.perf_counter()
                    if trace:
                        torch.cuda.nvtx.range_push("train")
                    lr = learning_rate(completed + 1, args.updates or args.steps, args.lr, args.lr_schedule,
                                       args.warmup_updates, args.min_lr) if scheduled else None
                    stats = train_tp(weights, cfg, group, optimizer, prompt, words, logp, lengths, adv, trainer,
                                     args.tis, trace, args.grad_clip, lr, temperature=train_temp,
                                     ppo_clip_low=args.ppo_clip_low, ppo_clip_high=args.ppo_clip_high)
                    completed = stats["optimizer_step"]
                    if scheduled:
                        stats["learning_rate"] = lr if stats["updated"] else None
                    if not publications.overlap:
                        torch.cuda.synchronize()
                    trained = time.perf_counter()
                    if trace:
                        torch.cuda.nvtx.range_pop()
                sent, copied, verified = publications.finish(rank, source, wire, weights, transfer, args.direct_ipc,
                                                            stats, trained, trace)
                if trace:
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.nvtx.range_push("repack")
                if sent and local_pack:
                    nvfp4.repack(transfer)
                if sent and (args.mlp_step or args.projections != "off"):
                    if isinstance(plan, Projections):
                        refresh_projections(plan, weights)
                    elif plan is not None:
                        repack(plan, weights)
                    dist.barrier()
                    torch.cuda.synchronize()
                if trace:
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.profiler.stop()
                if rank == 0:
                    total = (time.perf_counter() - start) * 1000
                    assert stats["optimizer_step"] == version + int(stats["updated"]), "优化器与采样版本不连续"
                    version = stats["optimizer_step"]
                    row.update(stats, judge_ms=(scored - generated) * 1000, train_ms=(trained - scored) * 1000,
                               refresh_ms=copied, verify_ms=(verified - trained) * 1000 - copied,
                               repack_ms=total - (verified - start) * 1000, total_ms=total)
                    row.update(nvfp4.measurements(transfer))
                    if publications.overlap or publications.skip:
                        row.update(published=sent, publication=publications.count)
                        if not sent:
                            row["verify_kind"] = "skipped_unchanged"
                    print(json.dumps({k: v for k, v in row.items() if k != "items"}), flush=True)
            if rank == 0:
                row.update(start_ns=start_ns, end_ns=time.monotonic_ns())
                # 背景：重新编码文本可能改变词边界。前因：独立采样第二批起会分叉。
                # 过程：时间线任务在非采集批保存前三批原始整数、概率及优势。
                # 后果：固定输入复核不依赖解码文本，计时主实验不写额外文件。
                if sparse and args.trace_batch and not trace and 1 <= batch_id <= 3:
                    torch.save((prompt, words, logp, lengths, adv), folder / f"replay-{batch_id}.pt")
                records.append(row)
                with (folder / "batches.jsonl").open("a") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
            if greedy and rank == 0 and (args.task == "gsm8k" or checkpoints is not None):
                scores = record_eval(pending, row, args)
            if greedy and checkpoints is not None:
                meta = checkpoints.request(version, item[0], scores) if rank == 0 and scores else None
                checkpoints.save(weights, group, meta)
        if checkpoints is not None and not args.evaluate:
            meta = checkpoints.request(completed, "after", None) if rank == 0 else None
            checkpoints.save(weights, group, meta)
        if isinstance(plan, Projections):
            verify_refresh(plan, weights)
        nvfp4.verify_end(transfer, start_info if rank == 0 else None)
        if sparse and training:
            replicas = check_replicas(weights, trainer)
            if rank == 0:
                start_info["mesh"] = mesh_info(args, replicas)
        peak = torch.tensor([torch.cuda.max_memory_allocated()], device=device)
        peaks = peak.new_empty(WORLD)
        dist.all_gather_single(peaks, peak)
        manifests = [None] * WORLD
        manifest = engine.directory.name if engine is not None else None
        dist.all_gather_object(manifests, manifest)
        checks = [None] * WORLD
        dist.all_gather_object(checks, dict(local.counts) if isinstance(local, Projections) else {})
        if rank == 0:
            start_info["projection_counts"] = checks
        for pre in prefills.values():
            pre.graph.reset()
        for decoder in graphs.values():
            decoder.graph.reset()
        if isinstance(plan, Projections):
            plan.refresh.reset()
        del publications
        shard_size = wire.nbytes
        if args.direct_ipc and training: del mesh, trainer, local, weights, wire, optimizer
        elif not training and args.compact_ipc == "pipelined": del mesh, plan, local, weights, wire, transfer
        nvfp4.close(rank, source, args.compact_ipc)
        if rank == 0:
            summarize(folder, records, args, shard_size, peaks.tolist(), manifests, start_info)
    finally:
        dist.destroy_process_group()
