"""【建议Review阅读顺序第3/3步】同址引擎跨模块CPU核验。
背景：打包、缩批和优化器写回会分别改变行序、槽位和版本。
前因：只测单独内核无法识别错误概率来源、跨波错位或错误的恢复游标。
过程：使用真实分词器、题库和策略头，模拟设备入口与通信。
后果：检查不读取GPU状态，也不改动已有模型和训练文件。
"""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

import torch
import torch.distributed as dist

import b300_ep_fp8 as fp8
import b300_grpo_head as head
import b300_packed as packed
from b300_colocate import ColocateAdam, Responses, split_minibatches
from b300_colocate_state import load_state, save_state
from b300_shrink_rollout import Rollout
from check_m0_temp_ppo_cpu import cpu_addmm, cpu_launchers, cpu_mm
from check_v8_cpu import Codec
import colocate_data as data
import colocate_loop as loop
from countdown_data import completion, judge
from countdown_options import MATH_SPLITS, arguments
from grpo_log import evaluation, schedule
from hard_math_data import Problem, build_prompt, load_dataset, problem_key


def check_flags() -> None:
    """背景：两个训练入口共享任务参数。前因：新增默认值可能改变原命令。
    过程：分别核对旧入口枚举、同址默认值和全开参数。后果：长回答和多次更新只由新入口启用。"""
    parser = argparse.ArgumentParser()
    arguments(parser, 1e-6)
    loop.b300_decode.arguments(parser)
    assert next(a.choices for a in parser._actions if a.dest == "task") == ("countdown", "gsm8k"), "旧任务枚举改变"
    args = loop.options([])
    assert (args.task, args.eval_split, args.decode_slots, args.ppo_minibatches) == ("countdown", "val", 64, 1), "默认值错误"
    assert not any((args.ep_fp8_v10, args.packed_train, args.shrink_rollout, args.match_temperature,
                    args.save_state_dir, args.resume_state, loop.b300_decode.flags(args))), "默认启用了优化"
    assert args.packed_attn == "auto" and args.decode_reduce == "nccl", "默认后端改变"
    flags = "--task hard_math --eval-split aime25 --decode-attn split8 --decode-delta conv_l2 --decode-ab-fuse"
    flags += " --decode-shared-fuse --decode-reduce fused_uc --train-allreduce direct --ep-fp8-v10 --packed-train"
    flags += " --packed-attn fa4 --match-temperature --temperature .8 --ppo-clip-low .15 --ppo-clip-high .25"
    flags += " --ppo-minibatches 4 --logical-batch 256 --shrink-rollout --decode-slots 128 --steps 2 --updates 8"
    args = loop.options(flags.split(" ") + ["--save-state-dir", "states", "--resume-state", "previous"])
    assert args.ppo_minibatches == 4 and args.packed_attn == "fa4" and args.eval_split == "aime25", "多批解析错误"
    assert args.save_state_dir == Path("states") and args.resume_state == Path("previous"), "状态路径错误"
    assert all((args.ep_fp8_v10, args.packed_train, args.shrink_rollout, args.decode_ab_fuse, args.decode_shared_fuse)), "漏开开关"
    old = vars(parser.parse_args([]))
    assert not set(old).intersection(("packed_train", "decode_slots", "ppo_minibatches", "eval_split", "ep_fp8_v10",
                                      "shrink_rollout", "resume_state", "save_state_dir")), "同址选项泄漏"
    old_pi = torch.tensor([.4, .5]).log()
    weight = head.policy_weight(torch.tensor([.6, .4]).log(), torch.tensor([.1, .9]).log(), torch.tensor([1., -1.]),
                                2, True, 1., old_pi, 0., 0.)
    torch.testing.assert_close(weight, torch.tensor([1.5, -2/9]))
    print("PASS legacy CLI and unified opt-ins")


def check_math() -> None:
    """背景：竞赛题题号跨来源重复。前因：按原始行号去重不足以发现泄漏。
    过程：检查完整一轮等长八题、题干键隔离和四种评估分母，用分数答案测试两种终止实现。
    后果：中间答案框、带换行的新题和EOS均保留准确训练长度。"""
    tok, corpus = Codec(), load_dataset()
    args = loop.options(["--task", "hard_math", "--steps", "4631", "--capacity", "1536", "--response", "1024",
                         "--evaluate", "512", "--shrink-rollout"])
    with patch.object(data, "load_dataset", return_value=corpus):
        jobs = loop.logical_jobs(args, tok)
    waves = [group[0] for phase, group in jobs if phase == "train"]
    rows = [r for b in waves for r in b]
    assert len(corpus.train) == 38571 and len({r[0] for r in rows}) == len(rows) >= 37000, "覆盖不足或重复"
    assert all(len(b) == 8 and len({len(r[1]) for r in b}) == 1 and len(b[0][1]) <= 512 for b in waves), "不是等长八题"
    reserved = {problem_key(r.problem) for group in (corpus.validation, *corpus.held_out.values()) for r in group}
    assert not reserved.intersection(problem_key(r[2].problem) for r in rows), "验证或外测题泄漏"
    assert all(ids == build_prompt(r, tok) for _, ids, r, _ in rows[::131]), "题干被修改"
    sample = SimpleNamespace(train=[r[2] for r in rows[:8]])
    first = data.math_waves(sample, tok, 512, 2, 42)
    assert first == data.math_waves(sample, tok, 512, 2, 42) and first[0] != first[1], "跨轮题序错误"
    args.capacity = 2048
    for split, size in MATH_SPLITS.items():
        args.eval_split, args.evaluate = split, size
        checks = data.math_eval(corpus, tok, args)
        actual = sorted((i, row) for b in checks for i, _, row, _ in b)
        expect = corpus.validation if split == "val" else corpus.held_out[data.EXTERNAL[split]]
        assert actual == list(enumerate(expect)), "评估来源或补齐分母错误"
        items = [dict(index=i, overlap=False, reward=1.) for i, _ in actual]
        assert evaluation(items, args)["total"] == size, "评估覆盖错误"
    rules = data.stop_rules(args, 248044, torch.device("cpu"))
    row = Problem("test", 17, "question", "1/2")
    answer = r"First \boxed{3}. Actually \boxed{\frac{2}{4}}"
    for ending in ("\nProblem:", "\n\nProblem:", "<|endoftext|>"):
        ids = tok.encode(answer + ending + r" next \boxed{99}")
        state = depth = torch.zeros(1, dtype=torch.long)
        for i, word in enumerate(ids):
            stop, state, depth = rules.advance(torch.tensor([word]), None, None, None, state, depth)
            if stop.item():
                break
        text, length = completion(tok, ids, 248044, False, True)
        assert stop.item() and i + 1 == length == len(tok.encode(answer + ending)), "CPU与设备终止词错位"
        assert text.strip() == answer, "被中间框截断或混入新题"
        result, _, _ = judge(tok, torch.tensor([ids]), [(0, [], row, False)], True, 248044, "hard_math",
                             limits=torch.tensor([length]))
        assert result[0]["text"] == text and result[0]["length"] == length and result[0]["reward"] == 1, "缩批结果错误"
    words = torch.tensor([ids, [248044] * len(ids)] * 32)
    items, lengths, adv = judge(tok, words, [(0, [], row, False)] * 8, False, 248044, "hard_math")
    assert items[0]["reward"] == 1 and lengths.tolist() == [length, 1] * 32 and adv.tolist() == [1., -1.] * 32, "判分错误"
    print(f"PASS {len(rows)}/{len(corpus.train)} unique exact-8 problems, no leakage, all splits, stop tokens and SymPy")


def check_ppo(use_pack: bool, fast: bool) -> None:
    """背景：四波依次有正常梯度、全同分、全截断和部分截断。前因：错误重算旧策略会使比值恒为1。
    过程：用两词词表运行实际策略头，模拟DP两侧相同输入，首步只改动第一个词的分数。
    后果：仅两次写回，旧概率与行为概率分离，温度、分母、裁剪和学习率均可独立验证。"""
    run = loop.ColocateRun.__new__(loop.ColocateRun)
    run.args = loop.options(["--logical-batch", "256", "--ppo-minibatches", "4", "--prune-zero-adv", "--ep-fp8-v10",
                             "--temperature", ".5", "--match-temperature", "--ppo-clip-low", ".15", "--ppo-clip-high", ".2",
                             "--warmup-updates", "2", "--lr", ".01", "--packed-attn", "sdpa", "--max-train-tokens", "128"])
    run.args.packed_train = use_pack
    tp, dp = Mock(), Mock()
    tp.size.return_value, tp.rank.return_value = 1, 0
    dp.size.return_value, dp.rank.return_value = 2, 0
    run.groups = SimpleNamespace(dp_group=dp)
    run.trainer = SimpleNamespace(group=tp, head_lib=cpu_launchers(.5) if fast else None)
    run.total, run.cfg, run.sampler, run.checks = 32, {}, object(), []
    run.w = {"lm_head.weight": torch.zeros(2, 1, dtype=torch.bfloat16), "x": torch.ones(1, dtype=torch.bfloat16, requires_grad=True)}
    rates, trace, waves = [], [], []
    for i in range(4):
        labels = torch.tensor([0, 0, 1, 1] * 16 if i != 3 else [0] * 64)
        adv = torch.tensor([1., 1., -1., -1.] * 16) if i != 1 else torch.zeros(64)
        prompt = torch.arange(64)[:, None].expand(-1, i+2) + i*64
        waves.append(Responses(prompt, labels[:, None], torch.full((64, 1), -math.log(8)), torch.ones(64).long(), adv))
    parts = split_minibatches(waves, 5)
    assert all(len(w.prompt) % 8 == 0 for part in parts for w in part), "拆开了同题回答"
    assert [i for part in parts for w in part for i in w.prompt[:, 0].tolist()] == list(range(256)), "跨波漏题或重复"

    def hidden(ids: torch.Tensor) -> torch.Tensor:
        """背景：冻结和反传必须分开。前因：相同版本无法暴露调用顺序。
        过程：按是否可导记录步号并展开一个标量。后果：前驱行与反传都走真实索引。"""
        trace.append((torch.is_grad_enabled(), len(rates)))
        return run.w["x"].expand(*ids.shape, 1)

    def apply(dw: torch.Tensor, lr: float, clip: float) -> float:
        """背景：首次更新后正负标签概率反向变化。前因：全截断步写回会污染测试。
        过程：只接受非零梯度，清理主干梯度并推进版本。后果：可核对下一次学习率。"""
        assert dw.abs().sum() and run.w["x"].grad is not None, "零梯度仍更新"
        rates.append(lr)
        run.w["x"].grad = None
        run.w["lm_head.weight"][0] = .5
        run.optimizer.opt.step += 1
        return float(len(rates))

    def reduce(value: torch.Tensor, group: object, op: object = None) -> None:
        """背景：两侧词数相同。前因：词表只有一片，不能同时翻倍。
        过程：只模拟DP求和。后果：两种分母可以分别验证。"""
        if group is dp:
            value.mul_(2)

    run.optimizer = SimpleNamespace(opt=SimpleNamespace(step=0), weights=run.w, groups=run.groups, apply=apply)
    key = "policy_head_fast" if fast else "policy_head"
    entry = train.policy_head_fast if fast else train.policy_head
    row = dict(version=0)
    with patch.multiple(train, SHARD=2, VOCAB=2, TP=1), patch.multiple(head, SHARD=2, TP=1), \
            patch.object(torch.Tensor, "is_cuda", True), patch.object(torch.Tensor, "data_ptr", lambda x: x), \
            patch.object(torch, "mm", cpu_mm), patch.object(torch, "addmm", cpu_addmm), \
            patch.object(dist, "all_reduce", reduce), patch.object(dist, "all_gather_single", lambda out, x, group: out.copy_(x)), \
            patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "current_stream", return_value=Mock(cuda_stream=7)), \
            patch.object(train, "forward", lambda ids, w, cfg, group, plan: hidden(ids)), \
            patch.object(packed, "packed_hidden", lambda p, w, cfg, m, backend, stats=None: hidden(p.tokens)), \
            patch.object(train, key, wraps=entry) as calls, patch.object(mesh, "refresh_fp8", return_value=7.) as refresh:
        run.step(waves, row)
        assert rates == [.005, .01] and row["optimizer_step"] == row["num_updates"] == 2, "跳步仍推进调度"
        assert [r["updated"] for r in row["minibatches"]] == [True, False, False, True], "全截断或全零跳步错误"
        assert trace[:len(calls.call_args_list)] == [(False, 0)] * calls.call_count, "旧策略未在首步之前全部冻结"
        for c in calls.call_args_list:
            total, temp, old, low, high = c.args[-5:]
            assert (total, temp, low, high) == (64, .5, .15, .2) and c.args[6].use_grpo_tis_clip, "策略参数错误"
            torch.testing.assert_close(old, torch.full_like(old, -math.log(2)))
        assert abs(row["behavior_drift_mean"] - math.log(4)) < 1e-6 and row["drift_mean"] > 0, "漂移口径错误"
        assert row["clip_frac"] == .5 and row["global_l2"] == 2 and row["fp8_refresh_ms"] == 7., "截断率或范数错误"
        run.step([waves[1]] * 4, dict(version=2))
        refresh.assert_called_once_with(run.sampler)
    print(f"PASS frozen PPO packed={use_pack} fast={fast}, disjoint groups, clipped skip, LR and shadow refresh")


def check_fp8() -> None:
    """背景：影子权重与共享工作区绑定图地址。前因：重分配或误用预填充会改变训练基准。
    过程：模拟量化和投影，核对40层原位刷新、16至512行解码、超界及短提示回退。
    后果：原分片和临时区地址不变，解码不派发专家输入。"""
    wire = torch.arange(120).bfloat16()
    names = ("gate.weight", "experts.gate_up_proj", "experts.down_proj")
    shards = [ep.Shard(0, i, dict(zip(names, part, strict=True)), {}, Mock()) for i, part in enumerate(wire.chunk(40))]
    sampler = mesh.Mesh(Mock(), shards, {})
    work = fp8.Workspace(torch.empty(568), torch.empty(4096, 1), torch.empty(4096, 1))
    shadows = [Mock() for _ in shards]
    with patch.object(torch.cuda, "current_stream"), patch.object(mesh, "bind_fp8") as bind, \
            patch.object(mesh, "allocate_workspace", return_value=work) as allocate, \
            patch.object(mesh, "pack_layer", side_effect=shadows * 2) as pack:
        mesh.refresh_fp8(sampler)
        mesh.refresh_fp8(sampler)
        assert pack.call_count == 80 and bind.call_count == allocate.call_count == 1, "重复分配工作区或刷新缺层"
        for i, shard in enumerate(shards):
            assert shard.fp8.layer is shadows[i] and shard.fp8.workspace is work, "影子或临时区被替换"
            assert pack.call_args_list[40+i].kwargs["out"] is shadows[i], "未原位刷新"
        assert torch.equal(wire, torch.arange(120).bfloat16()), "原始分片被改写"
    with patch.object(torch.cuda, "current_stream"), patch.object(ep, "select", return_value=(None, None)), \
            patch.object(ep, "count_layout"), patch.object(ep, "shared"), patch.object(ep, "project") as bf16, \
            patch.object(ep, "merge"), patch.object(fp8, "project_fp8_v10") as project, patch.object(fp8, "combine_fp8_v10") as combine:
        for n in (16, 32, 64, 128, 512):
            x = torch.empty(n, 1)
            ep.local(x, shards[0], "warp", torch.empty_like(x))
            args = project.call_args
            assert args.args[0] is x and args.kwargs["bm"] == 16 and args.args[3] is shadows[0], "解码地址错误"
            assert len(args.args[4].rows) == 8*n and args.args[4].rows.data_ptr() == work.rows.data_ptr(), "容量视图错误"
        for n in (64, 513):
            x = torch.empty(n, 1)
            ep.local(x, shards[0], "warp", torch.empty_like(x), decode=n == 513)
        assert project.call_count == combine.call_count == 5 and bf16.call_count == 2, "投影合并或预填充回退错误"
    print("PASS 40 persistent shadows, shared workspace, adaptive BM16 and BF16 fallback")


def check_buckets() -> None:
    """背景：大图的对端指针只接受64行。前因：初始化时不能预知缩批宽度。
    过程：模拟单层解码，检查逐图选择共享分支、归约和递推。后果：小图仍可使用融合递推。"""
    sampler = mesh.Mesh(Mock(), [Mock()], {}, peer=Mock(spec=mesh.FusedPeer), decode=Mock())
    weights = dict.fromkeys(["embed_tokens.weight", "layers.0.input_layernorm.weight",
                             "layers.0.post_attention_layernorm.weight", "layers.1.input_layernorm.weight"])
    for n in (128, 64, 32, 16):
        x = torch.zeros(n, 1, 4)
        with patch.object(mesh, "embed", return_value=x), patch.object(mesh, "delta", return_value=x) as delta, \
                patch.object(mesh, "skip", return_value=(x, x)) as skip, patch.object(mesh, "local") as local, \
                patch.object(mesh, "_exchange", return_value=x), patch.object(dist, "all_reduce") as reduce:
            mesh.mesh_hidden(torch.ones(n, 1).long(), weights, dict(layer_types=["linear_attention"]),
                             sampler, {"cache": None}, torch.zeros(1).long())
            assert delta.call_args.kwargs["step"] is sampler.decode, "缩批误关递推"
            assert skip.call_args.args[-1] is (sampler.peer if n == 64 else None), "对端指针越界"
            assert local.call_args.args[7] is (sampler.decode.shared if n == 64 else None), "共享融合越界"
            assert reduce.call_count == int(n != 64) and local.call_args.kwargs["decode"], "归约或解码标记错误"


def check_decode() -> None:
    """背景：对端归约与共享专家只接受64行。前因：贪心和训练批量不同，不能各持有一套缓存。
    过程：模拟启动、两种图和交错的双副本输出，检查分组、工作区及终止概率。
    后果：关闭固定行核不影响注意力和递推，检查指纹仍读原分片。"""
    groups = SimpleNamespace(tp_group=object(), dp_group=Mock())
    groups.dp_group.rank.return_value = 0
    wire = torch.zeros(1)
    for batch in (64, 256):
        args = loop.options(["--decode-reduce", "fused_uc", "--decode-shared-fuse", "--decode-attn", "split4",
                             "--decode-delta", "conv_l2", "--train-allreduce", "borrow", "--check-replicas",
                             "--logical-batch", str(batch), "--shrink-rollout", "--decode-slots", "128", "--ep-fp8-v10"])
        parts = (dict(eos_token_id=1), {}, wire, Mock(), Mock())
        with patch.object(loop, "load_colocated", return_value=parts), patch.object(dist, "get_rank", return_value=1), \
                patch.object(loop, "ColocateAdam"), patch.object(loop, "decode_peer") as peer, patch.object(torch.cuda, "Event"), \
                patch.object(loop.b300_decode, "build") as build, patch.object(loop, "replica_checks", return_value=[]) as checks, \
                patch.object(mesh, "refresh_fp8") as refresh, patch.object(ar, "create_train_ar") as pool, \
                patch.object(loop.CacheArena, "allocate") as arena, patch.object(loop, "stop_rules"), \
                patch.object(loop, "ShrinkingDecoder") as decoder, patch.object(loop, "shrink_outputs"), patch.object(torch.cuda, "synchronize"):
            run = loop.ColocateRun(args, groups)
            pool.assert_called_once_with(groups.tp_group, "borrow")
            peer.assert_called_once_with(groups.tp_group, "nccl" if batch == 64 else "fused_uc")
            effective = build.call_args.args[0]
            assert effective.decode_shared_fuse == (batch > 64) and effective.decode_attn == "split4", "定宽保护错误"
            assert effective.decode_delta == "conv_l2" and checks.call_args.args[0] is wire, "递推或指纹输入错误"
            refresh.assert_called_once_with(run.sampler)
            prompt = torch.ones(64, 3).long()
            run.generate([prompt], True)
            run.generate([prompt] * (batch // 64), False)
            assert arena.call_count == 1 and decoder.call_count == 2, "训练和评估重复分配缓存"
            assert all(c.kwargs["arena"] is run.arena for c in decoder.call_args_list), "图没有共享缓存"
    inputs = [torch.full((64, i+1), i) for i in range(4)]
    ids = torch.tensor([0]*64 + [2]*64)[:, None]
    fake = Rollout(ids, -ids.float(), torch.ones(128).long())
    with patch.object(data, "rollout", return_value=fake) as sample, patch.object(data, "gather_responses") as gather:
        gather.side_effect = [torch.vstack((ids, ids+1)), torch.vstack((-ids, -ids-1)), torch.ones(256).long()]
        out = data.shrink_outputs(Mock(), inputs, groups.dp_group, args, Mock())
        assert len(sample.call_args.args[1]) == 128, "未合并同一副本的多波提示"
        assert all((x == i).all() and (p == -i).all() and (n == 1).all() for i, (x, p, n) in enumerate(out)), "波序错误"
    print("PASS TP4 kernel guards, canonical wire checks, single cache and DP ordering")


def check_resume() -> None:
    """背景：续训前已跳过一次全零采样。前因：真实版本与数据游标不同，指针表还引用原始张量。
    过程：保存两代CPU张量后清空，检查原位恢复、专家同步和下一批版本。
    后果：不会重复消费题目，也不会在恢复时重置优化器步数。"""
    args = loop.options(["--expert-zero1", "--ppo-minibatches", "2", "--steps", "4", "--updates", "4"])
    opt = ColocateAdam.__new__(ColocateAdam)
    world = Mock()
    world.size.return_value, world.rank.return_value = 1, 0
    opt.groups, opt.expert_zero1 = SimpleNamespace(world_group=world, dp_group=object()), True
    param = torch.zeros(3, dtype=torch.bfloat16)
    tensors = [torch.arange(3).float() + i + .01 for i in range(3)]
    opt.weights = {"x": param}
    opt.opt = SimpleNamespace(params=[("x", param)], masters=tensors[:1], moments=[tuple(tensors[1:])], step=1, lr=.1)
    with tempfile.TemporaryDirectory() as folder, patch.object(dist, "broadcast") as sync, \
            patch("b300_colocate.EXPERT_OWNERS", {"x": 0}):
        save_state(Path(folder), opt, 1, args)
        opt.opt.step = 2
        tensors[0].add_(10)
        expected = [x.clone() for x in tensors]
        save_state(Path(folder), opt, 3, args)
        opt.opt.step, opt.opt.lr = 0, 0.
        for t in tensors:
            t.zero_()
        cursor, rng = load_state(Path(folder), opt, args)
        assert cursor == 3 and opt.opt.step == 2 and opt.opt.lr == .1 and torch.equal(rng, torch.get_rng_state()), "步号或随机流错误"
        assert all(torch.equal(a, b) for a, b in zip(tensors, expected, strict=True)), "未原位恢复主权重与两个动量"
        assert torch.equal(param, tensors[0].bfloat16()), "模型权重未恢复"
        sync.assert_called_once_with(param, group=opt.groups.dp_group, group_src=0)
    records = []
    jobs = schedule([("train", i) for i in range(4)], records, args, cursor, opt.opt.step)
    assert next(jobs) == ("train", 3), "续训重放了已消费批次"
    records.append(dict(phase="train", version=2, optimizer_step=4, updated=True, num_updates=2))
    assert not list(jobs), "未在更新目标处结束"
    print("PASS checkpoint rotation, owned tensors, in-place restore, RNG and data cursor")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU检查必须启用断言")
    torch.set_num_threads(1)
    with patch.dict(sys.modules, {k: Mock() for k in ("causal_conv1d", "fla.modules.fused_norm_gate", "fla.ops.gated_delta_rule")}):
        import b300_ep as ep
        import b300_mesh as mesh
        import b300_train as train
        import b300_train_ar as ar

        check_flags()
        check_decode()
        check_buckets()
        check_fp8()
        check_resume()
        for use_pack in (False, True):
            for fast in (False, True):
                check_ppo(use_pack, fast)
        check_math()
    assert not torch.cuda.is_initialized(), "CPU测试不能初始化CUDA"
    print("UNIFY M1234 CPU PASS")
