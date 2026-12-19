"""【建议Review阅读顺序第3/3步】在CPU逐条核对整轮题序、滚动采样和续训。
背景：每题独立抽样八次。前因：只比总词数无法发现混题或错位。
过程：逐题对照预填和解码，模拟提交中断。后果：CPU覆盖缓存、判分、训练与恢复。"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

from b300_colocate import Responses, prune_zero_advantage, split_minibatches
from b300_colocate_state import load_state, restore_checkpoints, save_state
from b300_colocate_train import pack_sequences
from b300_packed import packed_prefill
from b300_rolling_pool import CAP, EOS, MARKER, RollingDecoder, detect_repetition
from b300_shrink_rollout import CacheArena
from b300_stop_rules import StopRules
import colocate_data as data
from colocate_loop import ColocateRun, options
from countdown_data import judge
from grpo_log import schedule
import hard_math_data as math_data

FLAGS = ["--task", "hard_math", "--rolling-pool", "--packed-train", "--logical-batch", "2048",
         "--capacity", "8192", "--response", "6144", "--state-every", "7"]

def check_manifest() -> None:
    """背景：38571题多出171题。前因：按批量向下取整或跨轮补齐都会改变最后一批。
    过程：用超长题和2048词题检查两轮。后果：每轮只采合法题一次，续训只执行未提交尾批。"""
    corpus = SimpleNamespace(train=[SimpleNamespace(index=i) for i in range(38572)], validation=(), held_out={})
    tok, previous = Mock(), []
    for epochs in (1, 2):
        args = options(FLAGS + ["--epochs", str(epochs)])
        with patch.object(data, "load_dataset", return_value=corpus), patch.object(data, "dataset_digest", return_value="abc"), \
                patch.object(data, "build_prompt", lambda r, t: [r.index] * (2049 - r.index if r.index < 2 else 1)):
            jobs = data.logical_jobs(args, tok)
        assert args.steps == len(jobs) == 151 * epochs and jobs[:len(previous)] == previous, "轮次影响已提交前缀"
        for start in range(0, len(jobs), 151):
            rounds = [groups[0] for phase, groups in jobs[start:start + 151] if phase == "train"]
            assert list(map(len, rounds)) == [256] * 150 + [171], "尾批被丢弃或补齐"
            ids = [entry[0] for batch in rounds for entry in batch]
            assert sorted(ids) == list(range(1, 38572)), "清单漏题、重复或遗漏长提示"
        previous = jobs
    assert jobs[0] != jobs[151], "第二轮未重新洗牌"
    check_recovery(jobs)
    print("PASS 38571 unique IDs per epoch, 150 x 256 + 171, two epochs, crash recovery")

def check_recovery(jobs: list) -> None:
    """背景：游标150时只提交147次更新。前因：下一次写盘时断电不能推进清单。
    过程：模拟替换失败，核验主权重、动量、随机流与最佳模型。后果：仅原题库可从尾批续训。"""
    with tempfile.TemporaryDirectory() as directory:
        version = Path(directory) / "update-000140"
        version.mkdir()
        (version / "checkpoint_meta.json").write_text(json.dumps(dict(update_step=140, eval_score=.75)))
        (version.parent / "best").symlink_to(version.name)
        args = options(FLAGS + ["--epochs", "2", "--save-dir", directory, "--resume-state", directory])
        args.steps, args.dataset_digest, args.last_checkpoint = len(jobs), "abc", 140
        world = Mock(rank=lambda: 0, size=lambda: 1)
        values = [torch.tensor([float(i)]) for i in range(1, 4)]
        opt = SimpleNamespace(params=[("p", torch.zeros(1))], masters=values[:1], moments=[values[1:]], step=147, lr=.01)
        owner = SimpleNamespace(groups=SimpleNamespace(world_group=world), opt=opt, sync_experts=Mock())
        rng = torch.get_rng_state()
        save_state(version.parent, owner, 150, args, best_score=.75)
        for value in values:
            value.zero_()
        opt.step = 148
        with patch.object(Path, "replace", side_effect=InterruptedError), TestCase().assertRaises(InterruptedError):
            save_state(version.parent, owner, 151, args, best_score=.8)
        cursor, state = load_state(version.parent, owner, args)
        assert (cursor, opt.step, args.best_score) == (150, 147, .75) and torch.equal(rng, state), "恢复版本或随机流错误"
        assert [v.item() for v in values] == [1, 2, 3] and opt.params[0][1].item() == 1, "状态恢复错误"
        restored = restore_checkpoints(args)
        assert (restored.best, restored.last, restored.previous) == (.75, 140, version), "最佳链接或导出步号错误"
        records, remaining = [], []
        for job in schedule(jobs, records, args, cursor, opt.step):
            remaining.append(job)
            records.append(dict(phase="train", version=opt.step, optimizer_step=opt.step, updated=False))
        assert remaining == jobs[150:], "续训重复消费或跳过了整批题"
        args.dataset_digest = "changed"
        with TestCase().assertRaises(AssertionError):
            load_state(version.parent, owner, args)

def check_training() -> None:
    """背景：171题产生1368条回答，每行提示1至11词。前因：矩形尾列会将首标签移至负号填充。
    过程：拆五批删零优势行，再反查两副本词号。后果：监督位置对齐，分母保留被剪行。"""
    idx = torch.arange(171 * 8)
    width, length = idx % 11 + 1, idx % 5 + 1
    prompt = torch.where(torch.arange(11) < width[:, None], idx[:, None] + 1, -1)
    words = (idx[:, None] + 1) * 10 + torch.arange(5)
    wave = Responses(prompt, words, -words.float(), length, (idx % 3).float(), width)
    assert len(split_minibatches([wave], 200)) == 171, "尾批不能拆出空题组"
    seen = []
    for batch, in split_minibatches([wave], 5):
        assert len(batch.words) % 8 == 0, "小批边界拆开同题回答"
        b, denom = prune_zero_advantage(batch.prompt, batch.words, batch.logp, batch.lengths,
                                        batch.advantage, batch.prompt_lengths)
        assert denom == batch.lengths.sum() and (b.prompt_lengths == (b.prompt >= 0).sum(1)).all(), "分母或宽度错位"
        for rank in (0, 1):
            for pack in pack_sequences([b], rank, denom, 128, packed=True).batches:
                assert (pack.tokens[:pack.real_rows] > 0).all(), "打包包含填充"
                assert torch.equal(pack.response_old_logp, -pack.response_labels.float()), "标签对应概率错位"
                for pos, label in zip(pack.response_hidden_idx.tolist(), pack.response_labels.tolist(), strict=True):
                    row, col = divmod(label, 10)
                    seen.append(label)
                    start = pos - int(pack.positions[pos])
                    assert pos - start == width[row-1] - 1 + col, "首个或后续预测位置错误"
                    expected = [row] * int(width[row-1]) + words[row-1, :col].tolist()
                    assert pack.tokens[start:pos+1].tolist() == expected, "输入含填充或跨行"
    expected = words[(torch.arange(5) < length[:, None]) & (wave.advantage[:, None] != 0)]
    assert sorted(seen) == expected.tolist(), "监督词有遗漏或重复"
    print("PASS 1368 variable prompts, grouped splits, pruning and every packed predecessor")

def check_judge() -> None:
    """背景：尾批171题不能按8题重排。前因：逐条判分无法验证批量接口是否按序返回。
    过程：模拟交替命中的整批结果。后果：1368个奖励和优势都能按题号复原。"""
    tok = Mock(decode=lambda ids, skip_special_tokens: "answer")
    rows = [(i, [], math_data.Problem("cpu", i, "p", str(i)), False) for i in range(171)]
    tokens = torch.ones((1368, 2), dtype=torch.long)
    with patch.object(math_data, "verify_batch", create=True, return_value=[1., 0.] * 684) as verify:
        items, lengths, adv = judge(tok, tokens, rows, False, 0, "hard_math", limits=tokens[:, 0])
        assert verify.call_count == 1 and verify.call_args.args[0][-1] == ("answer", "170"), "批量判分顺序错误"
        assert lengths.sum() == len(items) == 1368 and adv.tolist() == [1., -1.] * 684, "动态判分错误"

def check_repetition() -> None:
    """背景：周期32和128是边界。前因：整块数量、跨度或有效长度少一词均不能命中。
    过程：对全部97个周期加入前缀和无效尾词，逐一改变最后一个有效词。后果：只识别完全相等的后缀。"""
    for period in range(32, 129):
        sequence = list(range(period)) * max(4, (255 + period) // period)
        assert detect_repetition([-1] + sequence + [-2], len(sequence) + 1), "完整重复未检出"
        assert not detect_repetition(sequence, len(sequence) - 1), "不够完整跨度"
        sequence[-1] = -1
        assert not detect_repetition(sequence, len(sequence)), "单词差异误报"
    assert not detect_repetition(list(range(129)) * 4, 516), "超长周期误报"

def check_replicas() -> None:
    """背景：171题两侧相差八行，单题时第二侧为空。前因：直接等分或补题会制造多余回答。
    过程：记录两侧通信输入并拼回原序。后果：仅通信补空行，空侧不调用前向。"""
    args = options(FLAGS + ["--epochs", "1", "--response", "3"])
    for count in (171, 1):
        prompts = torch.arange(count)[:, None].expand(-1, 3).clone()
        prompts[::2, -1] = -1
        prompt = prompts.repeat_interleave(8, dim=0)
        dp, decoder, first = Mock(), Mock(), []

        def sample(rows: list, steps: int, rules: StopRules) -> SimpleNamespace:
            """背景：两侧都应只读真实题。前因：通信负号不能进入前向。
            过程：按题号复制八个词号并附带固定长度。后果：可由输出反查原顺序。"""
            assert all(len(p) == 2 + p[0] % 2 and (p >= 0).all() for p in rows), "通信填充进入前向"
            ids = torch.stack([p[0] for p in rows]).repeat_interleave(8)
            tokens = ids[:, None].expand(-1, steps)
            return SimpleNamespace(tokens=tokens, logp=-tokens.float(), lengths=torch.full_like(ids, steps),
                                   stats=dict(hit_cap=len(ids), issued=2*len(ids), decode_steps=2))

        def gather(x: torch.Tensor, group: object) -> torch.Tensor:
            """背景：两侧通信必须等长。前因：空侧不能跳过集合通信。
            过程：按调用顺序合并两份张量。后果：每个字段均可检查补齐行数。"""
            if dp.rank() == 0:
                first.append(x)
                return torch.cat((x, x))  # [B,T | 1376,3 | int64或fp32 | 模拟两副本]
            left = first.pop(0)
            assert left.shape == x.shape, "通信未按整组对齐"
            return torch.cat((left, x))  # [B,T | 1376,3 | int64或fp32 | 副本顺序]

        decoder.rollout.side_effect = sample
        with patch.object(data, "gather_responses", gather):
            for rank in (0, 1):
                dp.rank.return_value = rank
                output, stats = data.variable_outputs(decoder, prompt, dp, args, StopRules((0,)))
        words, logp, lengths = output[0]
        assert not first and torch.equal(words[:, 0], prompt[:, 0]) and torch.equal(logp, -words.float()), "副本顺序错误"
        assert stats["hit_cap"] == len(lengths) == count * 8 and (lengths == 3).all(), "补齐参与判分"
        assert decoder.rollout.call_count == min(2, count), "空侧参与解码"

def reference_delta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                    output_final_state: bool, use_qk_l2norm_in_kernel: bool) -> tuple:
    """背景：单题无段界。前因：CPU不能发射FLA。过程：逐词更新八头矩阵。后果：独立核验末状态。"""
    assert output_final_state and use_qk_l2norm_in_kernel, "单题参考须归一化并保留末状态"
    q, k = (t.float() * torch.rsqrt(t.float().square().sum(-1, True) + 1e-6) for t in (q, k))
    state, out = torch.zeros(1, 8, 128, 128), torch.empty_like(v)  # [B,H,K,V | 1,8,128,128 | fp32 | 值连续]
    for t in range(q.size(1)):
        state *= g[:, t].exp()[..., None, None]
        kt = k[:, t, :, :, None]  # [B,H,K,1 | 1,8,128,1 | fp32 | 值轴广播]
        correction = (v[:, t] - (state * kt).sum(-2)) * beta[:, t, :, None]
        state += kt * correction.unsqueeze(-2)
        out[:, t] = (state * q[:, t, :, :, None]).sum(-2) / 128**.5
    return out, state

def check_prefill() -> None:
    """背景：前两题仅1和2词。前因：错误索引会从前题取卷积历史。
    过程：单题forward逐层对照乱序八槽。后果：覆盖末隐藏行、卷积、递推、KV前缀及未写区域。"""
    rng = torch.Generator().manual_seed(11)
    prompts = [torch.arange(n) + n for n in (1, 2, 3, 7, 13)]
    slots = torch.randperm(40, generator=rng).view(5, 8)  # [Q,G | 5,8 | int64 | 乱序槽]
    cfg = dict(layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10, hidden_size=2048, capacity=14)
    cache = CacheArena.allocate(41, 14, cfg, slots.device).cache
    norm = torch.zeros(2048, dtype=torch.bfloat16)
    w = {"norm.weight": norm, "embed_tokens.weight": torch.randn(26, 2048, generator=rng).bfloat16()}
    matrix = lambda rows, cols=2048: (torch.randn(rows, cols, generator=rng) / 64).bfloat16()
    linear = {"in_proj_qkv.weight": matrix(2048), "in_proj_a.weight": matrix(8), "in_proj_b.weight": matrix(8),
              "in_proj_z.weight": matrix(1024), "out_proj.weight": matrix(2048, 1024), "norm.weight": torch.ones(128),
              "conv1d.weight": torch.randn(2048, 1, 4, generator=rng).bfloat16(), "A_log": torch.zeros(8), "dt_bias": torch.zeros(8)}
    full = {"q_proj.weight": matrix(2048), "k_proj.weight": matrix(256), "v_proj.weight": matrix(256),
            "o_proj.weight": matrix(2048, 1024), "q_norm.weight": norm[:256], "k_norm.weight": norm[:256]}
    for i, key in enumerate(cache):
        w[f"layers.{i}.input_layernorm.weight"] = w[f"layers.{i}.post_attention_layernorm.weight"] = norm
        layer = linear if key.endswith("linear_attn.") else full
        w.update({key + name: value for name, value in layer.items()})
    conv = lambda x, w, activation: F.silu(F.conv1d(x, w[:, None], padding=3, groups=len(w))[..., :x.size(-1)])
    gate = lambda x, z, w, bias, activation, eps: (F.rms_norm(x.float(), w.shape, w, eps) * F.silu(z.float())).bfloat16()
    with patch.dict(sys.modules, {"causal_conv1d": Mock(causal_conv1d_fn=conv), "fla.modules.fused_norm_gate": Mock(rms_norm_gated=gate),
                                  "fla.ops.gated_delta_rule": Mock(chunk_gated_delta_rule=reference_delta)}):
        from b300_prefill import Mesh, forward
        mesh = Mesh(None, list(range(40)), {})
        local = lambda x, shard, mode, dst, side, dsmem, gemm, fused, ep, decode: dst.copy_(x / 64)
        with patch("b300_mesh.local", local), patch("torch.distributed.all_reduce", lambda out, group: None):
            last = packed_prefill(prompts, w, cfg, mesh, cache, slots)
            assert last.shape == (5, 2048) and last.dtype == torch.bfloat16 and not last.requires_grad, "末行形状或精度错误"
            for i, prompt in enumerate(prompts):
                ref = {}
                h = forward(prompt[None], w, cfg, None, ref, plan=mesh)
                assert torch.equal(last[i], h[0, -1]), f"第{i}题末隐藏行不符"
                for key, pair in ref.items():
                    for src, dst in zip(pair, cache[key], strict=True):
                        assert torch.equal(dst[slots[i]], src.expand(8, *src.shape[1:])), f"{key}第{i}题缓存错位"
                        assert not dst[-1].any(), "空槽被覆盖"
    print("PASS packed prefill vs single forward, 40 layers, lengths 1/2/3/7/13, eight slots each")

class Forward:
    """每层用少量数值记录题号、KV前缀与递推长度，保留真实槽轴和时间轴。"""

    def __init__(self, slots: int) -> None:
        """背景：十层KV和三十层递推均须随槽移动。前因：只测词号无法发现漏层。
        过程：用压缩的独立缓存构造真实槽池。后果：CPU只替代前向和抽样，不替代调度。"""
        kv = torch.zeros(slots, 1, 96, 1)  # [S,H,T,D | 256,1,96,1 | fp32 | 缩小头维]
        cache = {f"{i}.self_attn.": (kv.clone(), kv.clone()) for i in range(10)}
        cache.update({f"{i}.linear_attn.": (torch.zeros(slots, 3), torch.zeros(slots, 1)) for i in range(10, 40)})
        self.engine = RollingDecoder({"lm_head.weight": torch.empty(0)}, dict(capacity=96), SimpleNamespace(group=None),
                                     slots, CacheArena(cache))
        self.seen, self.trace = [], []
        for size in self.engine.sizes:
            graph = SimpleNamespace(replay=lambda n=size: self.decode(n))
            self.engine.graphs[size] = SimpleNamespace(graph=graph)

    def forward(self, prompt: torch.Tensor, w: dict, cfg: dict, group: object, cache: dict, plan: object) -> torch.Tensor:
        """背景：等长提示按最多16题预填。前因：重复八次前向仍可能给出相同输出。
        过程：记录真实输入题号和缓存宽度。后果：可单独核对每题恰好预填一次。"""
        assert cfg["capacity"] == prompt.size(1) and 1 <= len(prompt) <= 16, "临时缓存不符合预填上限"
        self.seen.extend(prompt[:, 0].tolist())
        kv = prompt[:, None, :, None].float()  # [Q,H,P,D | 16,1,7,1 | fp32 | 缩小头维]
        conv = prompt[:, :1].float().expand(-1, 3)
        for i, key in enumerate(self.engine.arena.cache):
            cache[key] = (kv + i, kv - i) if i < 10 else (conv + i, torch.full((len(prompt), 1), float(prompt.size(1))))
        return prompt[:, :, None]

    def draw(self, h: torch.Tensor, table: torch.Tensor, group: object, greedy: bool, temp: float) -> tuple:
        """背景：同题八条回答首词分开。前因：复制已抽样的词会使组内全部相同。
        过程：按提示编号和行号生成可逆词号。后果：首个题的首条回答在首词即终止。"""
        seq = (h[:, 0] - 1) * 8 + torch.arange(len(h)) % 8
        token = torch.where(seq == 0, 0, seq + 10)
        return token, -token.float()

    def decode(self, size: int) -> None:
        """背景：一行可能是第49词，另一行才到第9词。前因：错误移动缓存会改变历史长度。
        过程：按位置核验并更新前缀及下一词。后果：每次重放检测跨题污染与状态漏清零。"""
        d = self.engine
        self.trace.append((size, len(self.seen)))
        rows = torch.where(d.alive[:size])[0]
        seq, pos = d.logical_id[rows], d.pos[rows]
        q = seq // 8 + 1
        col = pos - (3 + (q - 1) % 5)
        assert torch.equal(col + 1, d.response_length[rows]), "逐槽待消费位置错误"
        assert torch.equal(d.group_id[rows], q - 1) and seq.unique().numel() == len(rows), "槽映射冲突"
        assert torch.equal(d.generation_id[rows], d.generation_base + seq + 1), "代号随复用或缩批错位"
        first = rows[col == 0]
        assert not d.stop_state[first].any() and not d.stop_depth[first].any(), "复用槽残留停止状态"
        assert torch.equal(d.ids[first, 0], d.logical_id[first] + 10), "首词未写入解码图"
        if len(first) or size != d.slots:
            for i, (a, b) in enumerate(d.arena.cache.values()):
                if i < 10:
                    last = d.prompt_length[rows] - 1
                    assert torch.equal(a[rows, 0, last, 0], q + i) and torch.equal(b[rows, 0, 0, 0], q - i), "KV错位"
                else:
                    assert torch.equal(a[rows, 0], q + i) and torch.equal(b[rows, 0], pos), "卷积或递推错位"
        for key, (_, state) in d.arena.cache.items():
            if key.endswith("linear_attn."):
                state[rows, 0] += 1
        d.pos.add_(d.alive).clamp_(max=d.capacity - 1)
        age, end = col + 2, 49 + 8 * (seq % 5)
        token = seq + 9 + age
        token[(seq % 2 == 0) & (age == end)] = 0
        token[(seq % 2 == 1) & (age == end-1)] = 1
        token[(seq % 2 == 1) & (age == end)] = 2
        d.ids[rows, 0] = token
        d.logp[rows] = -token.float() - (age - 1).float() / 128

def check_pool() -> None:
    """背景：256个槽分多次生成4096条回答。前因：仅比较均长不能发现终止词被覆盖。
    过程：逐词核对参考序列、概率、占用率和代号。后果：首词结束、跨词标记及复用槽均可复查。"""
    model = Forward(256)
    engine = model.engine
    run = ColocateRun.__new__(ColocateRun)
    run.args, run.graphs = options(FLAGS), {False: engine}
    engine.drained = False
    with TestCase().assertRaisesRegex(AssertionError, "训练槽仍存活"):
        run.generate([torch.ones(64, 3)], True)
    engine.drained = True
    prompts = [torch.full((3 + i % 5,), i+1) for i in range(512)]
    table = torch.zeros((3, 3, 3), dtype=torch.long)
    table[0, 1], table[1, 2] = torch.tensor([1, 1, 0]), torch.tensor([2, 0, -1])
    rules = StopRules((0,), classes=torch.arange(3), table=table, end=2)
    with patch.dict(sys.modules, {"b300_prefill": model, "b300_rollout": model}):
        result = engine.rollout(prompts, 73, rules)
        assert sorted(model.seen) == list(range(1, 513)), "预填重复或漏题"
        assert all(n == 256 or count == 512 for n, count in model.trace), "题目未空即缩批"
        assert result.stats["refills"] > 0 and engine.generation_id.max() > 1 and engine.drained, "未复用或未排空"
        assert not engine.alive.any() and engine.free_list == list(range(256)), "释放槽有遗漏或重复"
        assert result.stats["occupancy"] >= .9, f"有效占用不足{result.stats}"
        for reason, key in ((CAP, "hit_cap"), (EOS, "eos_stops"), (MARKER, "marker_stops")):
            assert result.stats[key] == (result.finish_reasons == reason).sum() > 0, "终止计数不一致"
        for seq, length in enumerate(result.lengths.tolist()):
            end = 1 if seq == 0 else 49 + 8 * (seq % 5)
            expected = list(range(seq + 10, seq + 10 + end))
            suffix = [1, 2] if seq % 2 else [0]
            expected[-len(suffix):] = suffix
            reason = CAP if end > 73 else MARKER if seq % 2 else EOS
            assert length == min(73, end) and result.finish_reasons[seq] == reason, "终止词或长度错误"
            assert result.tokens[seq, :length].tolist() == expected[:length], "与独立解码词号不同"
            probs = [-float(t) - j/128 for j, t in enumerate(expected[:length])]
            assert result.logp[seq, :length].tolist() == probs, "与独立解码概率不同"
        model.seen.clear()
        tail = engine.rollout(prompts[:1], 73, rules)
        assert model.trace[-1][0] == 16 and torch.equal(tail.tokens, result.tokens[:8]), "新轮尾题或最小图错误"
    print(f"PASS 4096 bit-exact trajectories, occupancy={result.stats['occupancy']:.2%}, refills={result.stats['refills']}")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU检查必须启用断言")
    torch.set_num_threads(1)
    for check in (check_prefill, check_manifest, check_training, check_judge, check_repetition, check_replicas, check_pool):
        check()
    assert not torch.cuda.is_initialized(), "CPU测试不能初始化CUDA"
    print("V11 ROLLING CPU PASS")
