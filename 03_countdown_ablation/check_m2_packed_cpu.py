"""【建议Review阅读顺序第1/2步】CPU核验变长边界、缩批缓存、真实词表和竞赛判分。
背景：GPU验证前即可检查索引、逻辑行号和奖励的确定性。
前因：只对齐长度无法发现错误标签、槽位覆盖、终止词概率或答案误判。
过程：使用独立期望值和脚本化解码器调用生产调度器，按真实来源行号检查判分。
后果：任何不一致都会报告所在分支，整个入口不加载GPU扩展。
"""
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_whitebox_engine"))

from tokenizers import Tokenizer
import torch

from b300_packed import CompactRouted, pack_batches, pack_sequences
from b300_shrink_rollout import BOX, TAG, CacheArena, StopRules, Wave, Rollout, buckets, rollout
from hard_math_data import TRAIN, build_prompt, extract_answer, grade_answer, load_dataset, problem_key, verify


def check_pack() -> None:
    """背景：第二条轨迹停用，末条只有终止词。前因：段长度和前驱索引均有减一边界。
    过程：核验两次打包的独立存储、填充段、逐词标签及反向散写。
    后果：整倍数、单行尾部和跨包时都没有空段或跨段损失。"""
    prompts = [[11, 12], [], [21, 22, 23], [31]]
    replies = torch.tensor([[13, 14, 0], [99, 99, 99], [24, 25, 26], [32, 0, 0]])
    lens = torch.tensor([2, 0, 3, 1])
    logp = -torch.arange(12, dtype=torch.float32).unflatten(0, (4, 3))  # [B,R | 4,3 | fp32 | 逐行编号]
    adv = torch.tensor([1., -1., 2., -2.])
    p, other = [pack_sequences(prompts, replies, lens, logp, adv) for _ in range(2)]
    assert p.cu_seqlens is not other.cu_seqlens and p.cu_seqlens.data_ptr() != other.cu_seqlens.data_ptr(), "FLA边界复用"
    assert p.cu_seqlens.dtype == torch.int64 and p.cu_seqlens32.dtype == p.seq_idx.dtype == torch.int32, "边界类型错误"
    assert all(t.is_contiguous() for t in (p.tokens, p.cu_seqlens, p.cu_seqlens32, p.seq_idx)), "布局不连续"
    assert p.offsets == (0, 3, 8, 9, 128) and p.cu_seqlens.tolist() == p.cu_seqlens32.tolist() == list(p.offsets), "段界错误"
    assert p.real_rows == 9 and p.tokens.tolist() == [11, 12, 13, 21, 22, 23, 24, 25, 31] + [0] * 119, "输入错位"
    assert p.seq_idx.tolist() == [[0]*3 + [1]*5 + [2] + [3]*119], "卷积段号错误"
    assert p.positions.tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 0] + list(range(119)), "位置未复位"
    assert p.response_hidden_idx.tolist() == [1, 2, 5, 6, 7, 8], "首词前驱错位"
    assert p.response_labels.tolist() == [13, 14, 24, 25, 26, 32], "回答标签错误"
    assert p.response_old_logp.tolist() == [0, -1, -6, -7, -8, -9], "旧概率未按有效回答收集"
    assert p.response_adv.tolist() == [1, 1, 2, 2, 2, -2], "优势错位"
    h = torch.randn(128, 5, requires_grad=True)
    p.gather(h).sum().backward()
    assert h.grad[:, 0].nonzero().squeeze(1).tolist() == p.response_hidden_idx.tolist(), "非回答损失泄漏"
    blocks = list(pack_batches([list(range(127)), [], list(range(125)), [31]], replies, lens, logp, adv, 128))
    assert [b.offsets for b in blocks] == [(0, 128), (0, 127, 128)], "整包不应额外填充"
    assert [v for b in blocks for v in b.response_labels.tolist()] == p.response_labels.tolist(), "微批遗漏回答"
    partial = pack_sequences(torch.ones(4, 4, dtype=torch.long), replies, lens, logp, logp, torch.tensor([2, 0, 3, 1]))
    assert partial.offsets == p.offsets and torch.equal(partial.response_old_logp, partial.response_adv), "逐词优势错位"
    one = pack_sequences([[1]], replies[:1], torch.ones(1, dtype=torch.int32), logp[:1], adv[:1])
    assert one.offsets == (0, 1, 128) and one.max_seqlen == 127, "最大填充段错误"
    print("PASS packed metadata, predecessor gather, loss mask and microbatches")


def check_autograd() -> None:
    """背景：CPU可运行因果SDPA和保存钩子。前因：仅检查前向无法验证梯度隔离及实际底层存储。
    过程：修改第二段并比较首段查询、键、值梯度，覆盖零、平均、偏斜和满容量保存。
    后果：验证框架级自动微分及字节计数，原生专家另在GPU脚本核验。"""
    pack = pack_sequences([[1]*7, [2]*9], torch.ones(2, 1, dtype=torch.long), torch.ones(2, dtype=torch.long),
                          torch.zeros(2, 1), torch.ones(2))
    data = [torch.randn(128, h, 256, dtype=torch.bfloat16) for h in (4, 1, 1)]
    results = []
    for delta in (0, 5):
        inputs = [x.clone() for x in data]
        for x in inputs:
            x[7:16] += delta
            x.requires_grad_()
        out = pack.attention(*inputs)
        grads = torch.autograd.grad(out.float().square().sum(), inputs)
        results.append([v[:7] for v in (out, *grads)])
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True)), "SDPA出现跨段前向或梯度泄漏"
    for count in (0, 4, 15, 16):
        hook = CompactRouted(count, 16)
        for width in (1024, 2048):
            x = torch.randn(16, width, dtype=torch.bfloat16, requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(hook.save, hook.restore):
                y = x.square()[:count]
            dx, = torch.autograd.grad(y.sum(), x)
            assert torch.equal(dx[:count], 2*x[:count]), "有效行梯度错误"
            assert hook.stored[width] == count*width*2, "切片仍持有全容量"
        inner = torch.randn(16, 512, dtype=torch.bfloat16, requires_grad=True)
        down = torch.randn(2, 2048, 512, dtype=torch.bfloat16, requires_grad=True)
        ends = torch.tensor([count//2, count], dtype=torch.int32)
        upstream = torch.randn(count, 2048, dtype=torch.bfloat16)
        with torch.autograd.graph.saved_tensors_hooks(hook.save, hook.restore):
            y = torch.nn.functional.grouped_mm(inner, down.mT, offs=ends)
        ref = torch.nn.functional.grouped_mm(inner, down.mT, offs=ends)
        dx, dw = torch.autograd.grad(y[:count], (inner, down), upstream)
        rx, rw = torch.autograd.grad(ref[:count], (inner, down), upstream)
        assert torch.equal(y[:count], ref[:count]) and torch.equal(dx[:count], rx[:count]), "有效专家行不符"
        assert torch.equal(dw, rw) and hook.stored[512] == 1024*count, "下投影梯度或存储错误"
        assert hook.saved_bytes == (16-count)*7168, "保存字节不符"
    print("PASS BF16 SDPA isolation and exact compact grouped_mm gradients")


class ScriptedDecoder:
    """真实调度循环的CPU后端，每行首词编码唯一逻辑编号。"""
    device = torch.device("cpu")
    capacity = 32

    def __init__(self, slots: int, prompts: list[list[int]], replies: list[list[int]]) -> None:
        """背景：每个逻辑行有自己的回答、概率和提示长度。前因：相同词号无法暴露错误槽位。
        过程：把期望输入和抽样结果分别编码，在虚拟KV、卷积和状态中保存来源。
        后果：每步都能核验所有仍存活的缓存与待消费词。"""
        self.sizes = buckets(slots)
        kv = torch.zeros((slots, 1, self.capacity, 1), dtype=torch.long)
        self.arena = CacheArena({"self_attn.": (kv, kv.clone()), "linear_attn.": (kv[:, 0, :1].clone(), kv[:, 0, :1].clone())})
        self.expected = torch.zeros((len(prompts), self.capacity), dtype=torch.long)
        self.samples = torch.full_like(self.expected, 99)
        for i, (p, r) in enumerate(zip(prompts, replies, strict=True)):
            self.expected[i, :len(p+r)] = torch.tensor(p+r)
            self.samples[i, len(p):len(p+r)] = torch.tensor(r)
        self.trace = []
        self.waves = 0

    def prefill(self, prompt: torch.Tensor) -> tuple:
        """背景：新波复用旧缓存。前因：未清理旧行会传播旧编号。
        过程：写入新波编号和前缀，模拟首个采样位置。后果：不同波使用相同底层地址。"""
        self.waves += 1
        self.pos = prompt.size(1)
        ids = prompt[:, 0] - 10000
        for t in self.arena.cache["self_attn."]:
            t[:len(ids), 0, :self.pos, 0] = prompt
        for t in self.arena.cache["linear_attn."]:
            t[:len(ids), 0, 0] = ids
        return self.draw(ids)

    def draw(self, ids: torch.Tensor) -> tuple:
        """背景：抽样概率需要随槽位移动。前因：提前停用后新概率不能覆盖原值。
        过程：同时编码逻辑行和绝对位置。后果：逐词概率可独立重建。"""
        return self.samples[ids, self.pos], -(ids*100 + self.pos).float()

    def decode(self, tokens: torch.Tensor) -> tuple:
        """背景：每次重放共享绝对位置。前因：只搬一类缓存会导致状态分裂。
        过程：验证编号、前缀历史和输入后再推进。后果：错误重排在第一次使用时失败。"""
        n = len(tokens)
        self.trace.append(n)
        a, b = self.arena.cache["linear_attn."]
        ids = a[:n, 0, 0]
        assert torch.equal(ids, b[:n, 0, 0]), "卷积和递推映射分裂"
        expected = self.expected[ids, :self.pos + 1]
        live = expected[:, -1] != 0
        assert torch.equal(tokens[live], expected[live, -1]), "强制提示或下一词映射错误"
        for t in self.arena.cache["self_attn."]:
            t[:n, 0, self.pos, 0] = tokens
            assert torch.equal(t[:n, 0, :self.pos+1, 0][live], expected[live]), "KV历史错位"
        self.pos += 1
        return self.draw(ids)


def check_rollout() -> None:
    """背景：停用行交错分布，包含多词标记、首词EOS和长度上限。
    前因：最后一波不足物理图宽，延迟轮询会继续计算已结束的行。
    过程：实际运行生产循环，检查全部输出、完整缓存、缩批宽度和非整波尾批。
    后果：逻辑行和每个终止词的概率必须逐项匹配。"""
    assert buckets(512) == (16, 32, 64, 128, 256, 512), "图宽序列错误"
    cfg = dict(hidden_size=2048, layer_types=["linear_attention", "full_attention"])
    arena = CacheArena.allocate(32, 17, cfg, torch.device("cpu"))
    full = [t for pair in arena.cache.values() for t in pair]
    assert len({t.untyped_storage().data_ptr() for t in full}) == 1, "缓存没有共享单一物理存储"
    assert sum(t.nbytes for t in full) == full[0].untyped_storage().nbytes(), "常驻缓存容量错误"
    for i, t in enumerate(full):
        assert t.data_ptr() % 32 == 0 and t.is_contiguous(), "图地址对齐错误"
        t[:, 0].zero_()
        t[20].fill_(i + 1)
    arena.compact(torch.arange(16, 32), 9)
    for i, t in enumerate(full):
        assert t[4].ravel()[0] == i+1, "缩批没有同步所有状态"
    assert not full[-1][4, :, 9:].any(), "不应移动未来KV"
    for n, slots, poll in ((1024, 256, 1), (517, 64, 3), (512, 128, 2)):
        prompts = [[i+10000] + [5]*(1+i%3) for i in range(n)]
        replies = []
        for i in range(n):
            delay = min(10, 2*((i+1) & -(i+1)).bit_length()-2)
            tail = [99] if i % 4 != 3 else [7, 8, 9]
            replies.append(([i+100]*delay + tail)[:11])
        engine = ScriptedDecoder(slots, prompts, replies)
        out = rollout(engine, prompts, 11, StopRules((99,), ((7, 8, 9),)), poll)
        assert engine.waves == (n+slots-1)//slots and 16 in engine.trace, "波数或最小图错误"
        for i, r in enumerate(replies):
            k = len(r)
            assert out.lengths[i] == k and out.tokens[i, :k].tolist() == r, f"轨迹{i}丢失或词号错误"
            assert out.logp[i, :k].tolist() == [-i*100-len(prompts[i])-j for j in range(k)], f"轨迹{i}概率错位"
            assert not out.tokens[i, k:].any() and not out.logp[i, k:].any(), "终止后数据污染"
    state = Rollout(torch.zeros(96, 3, dtype=torch.long), torch.zeros(96, 3), torch.zeros(96, dtype=torch.long))
    wave = Wave([[i] for i in range(64)], list(reversed(range(64))), state, buckets(64))
    wave.alive = torch.arange(64) % 5 == 2
    keep = wave.shrink(CacheArena({}), torch.arange(64), 1)
    assert keep[wave.alive].tolist() == list(range(2, 64, 5)), "存活槽顺序错误"
    assert wave.logical[wave.alive].tolist() == list(range(61, -1, -5)), "物理到逻辑映射错误"
    print("PASS shrinking rollout, 2053 trajectories, mixed widths, EOS, stop suffix and terminal logp")


def check_tokenizer(tokenizer: Tokenizer) -> None:
    """背景：真实词表可能把多个花括号合并为一个词。前因：按词号近似字符会提前终止。
    过程：用真实分词结果逐词执行转移表，对照完整字符串第一次出现的位置。
    后果：覆盖嵌套框、转义括号、标签后换行及跨词匹配。"""
    for marker, answer in ((TAG, "7</answer>"), (BOX, r"Final $\boxed{\frac{\sqrt{2}}{3}+\{1\}}")):
        rules = StopRules.from_tokenizer(tokenizer, (248044, 248046), marker)
        ids = tokenizer.encode(answer + "\nNext", add_special_tokens=False).ids
        state = depth = torch.zeros(1, dtype=torch.long)
        for i, token in enumerate(ids):
            stop, state, depth = rules.advance(torch.tensor([token]), None, None, None, state, depth)
            matched = answer in tokenizer.decode(ids[:i+1])
            assert stop.item() == matched, f"词内边界错误{token}"
            if stop.item():
                break
        assert matched and i+1 < len(ids), "未命中终止串"
    print("PASS Qwen tokenizer, closing tag and balanced boxed answers")


CASES = {
    TRAIN: {
        0: r"-\tfrac{4}{6}", 3: r"1/\sqrt2", 7: "10/6", 8: ".8", 9: r"\frac{1}{10^x}",
        11: ".2", 15: "0.90", 20: r"\dfrac{\sqrt5+1}{2}", 22: "4+a", 32: "-13.5",
        33: "22.5°", 35: ".78125", 37: r"\frac{24}{14}", 43: "75", 49: r"\frac56",
        58: "(x+y)(x-y)", 61: r"\sqrt{12}+3", 64: "13/2", 68: "-.0625", 69: "1.875",
        79: "x*y/(y-x)", 95: r"(36-4\pi\sqrt3)/27", 97: "2/5", 99: "1/3", 670: r"(-5/\sqrt3,5)",
    },
    "MATH-500": {
        0: r"(3,\pi/2)", 1: "-q+p", 2: r"\dfrac{28}{6}", 4: "Evelyn", 5: "042", 7: r"90^{\circ}",
        8: r"\sqrt{117}", 10: "2,220", 11: "6/112", 14: "sqrt(51)", 15: "6-5*i", 17: "π",
        23: "5", 31: r"\sqrt{242}", 33: "0.3888", 44: "5/4", 51: "(x-1)(x^4+x^2+1)",
        53: "-π/6", 54: "3/20", 60: "(12/2,31,-1)", 73: r"\frac{\sqrt{27}}{4}", 74: r"\cos(x)/\sin(x)", 98: "2(k+1)",
        102: "ab+2a+5b+10", 103: r"\left(3,4\right]", 106: "4/3", 146: r"1/\sqrt3", 162: ".34",
        166: "270/7", 198: "10080", 206: "(1.5,-13)", 217: "11111111100", 235: "5/9",
        242: "32348", 257: "864", 264: "1.8", 293: "(0.6,8/3]", 305: "9/19", 383: "[-2,7]", 431: "[π^2/8,5π^2/4]",
    },
    "AIME_2024": {0: "033", 1: "023", 2: "58*2", 3: "809.0", 8: "025", 10: "540", 11: "045", 24: "073"},
    "AIME_2025": {0: "070", 1: "294*2", 2: "016", 7: "077", 8: "062", 9: "081", 16: "7^2", 26: "019"},
}
WRONG = [(TRAIN, 0, "2/3"), (TRAIN, 3, r"\sqrt{2}"), (TRAIN, 8, "8%"), (TRAIN, 58, "(x-y)^2"),
         ("MATH-500", 0, r"(\pi/2,3)"), ("MATH-500", 1, "q-p"), ("MATH-500", 5, "0043"),
         ("MATH-500", 103, "(3,4)"), ("MATH-500", 1, "p+q"), ("MATH-500", 2, r"\frac{14}"),
         ("AIME_2024", 0, "0330"), ("AIME_2025", 0, "071"), ("AIME_2025", 0, "70/0")]


def check_math(tokenizer: Tokenizer) -> None:
    """背景：真实四份文件的列名和答案风格不同。前因：自造标准值或仅做同串对比无法验证判分。
    过程：按原始行号对照人工改写的等价式和错误答案，再核验污染隔离、超时及畸形输出。
    后果：所有测试对真实答案判分，任何误判都报告数据集、行号与输入。"""
    data = load_dataset(seed=2026)
    deep = data.train + data.validation + data.excluded
    assert len(deep) == len({r.index for r in deep}) == 39094 and len(data.validation) == 512, "训练记录遗漏"
    quarantined = [2918, 3479, 4714, 6070, 6078, 6150, 6157, 6159, 6458, 36994, 36996]
    assert [r.index for r in data.excluded] == quarantined, "需复核隔离行"
    val = {problem_key(r.problem) for r in data.validation}
    train = {problem_key(r.problem) for r in data.train}
    test = {problem_key(r.problem) for rows in data.held_out.values() for r in rows}
    assert not train & val and not (train | val) & test, "训练验证或测试题污染"
    assert data.sample(64, 42) == load_dataset(seed=2026).sample(64, 42) != data.sample(64, 43), "种子采样异常"
    assert len({len(build_prompt(r, tokenizer)) for r in data.sample(16, 2026)}) > 1, "提示被补齐"
    sources = {TRAIN: sorted(deep, key=lambda r: r.index), **data.held_out}
    cases = [(name, i, pred, True) for name, pairs in CASES.items() for i, pred in pairs.items()]
    cases.extend((name, i, pred, False) for name, i, pred in WRONG)
    for name, i, pred, expected in cases:
        gold = sources[name][i].answer
        solution = r"Earlier \boxed{999}. Final \boxed{" + pred + "}"
        assert verify(solution, gold) is expected, (name, i, solution, gold, expected)
    for rows in (data.train, data.validation, *data.held_out.values()):
        for row in rows:
            assert verify(r"\boxed{" + row.answer + "}", row.answer), (row.source, row.index, row.answer)
    assert verify("#### 042", 42) and verify("<answer>2/4</answer>", "0.5"), "备用标记判分失败"
    assert verify(r"\boxed{\boxed{\tfrac12}}", "1/2"), "内层答案框错误"
    nested = "{" * 2000 + "42" + "}" * 2000
    assert extract_answer(r"\boxed{" + nested + "}") == nested, "深层嵌套提取失败"
    for bad in ("", "42", r"\boxed{}", r"\boxed{42", r"\boxed{\frac{}{}}", r"\boxed{1/0}",
                r"\boxed{2^2^20000}", r"\boxed{__import__('os')}", r"\boxed{42}\boxed{", "<answer>42"):
        assert not verify(bad, "42"), f"错误奖励{bad}"
    assert not grade_answer("sqrt(4)", "2", timeout=1e-9) and grade_answer("sqrt(4)", "2"), "超时未隔离或恢复"
    evaluation = sum(len(rows) for rows in data.held_out.values())
    print(f"PASS dataset split, {len(deep)} DeepScaleR rows, {len(data.train)} train, {len(data.validation)} validation,"
          f" {len(data.excluded)} excluded, {evaluation} held out")
    total = len(data.train) + len(data.validation) + evaluation
    print(f"PASS verifier, {len(cases)}/{len(cases)} real-answer cases, {total} round trips, malformed input and timeout recovery")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU checks require enabled assertions")
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(2026)
    check_pack()
    check_autograd()
    check_rollout()
    vocab = Tokenizer.from_file(str(ROOT / ".lab/models/Qwen3.5-35B-A3B-Base/tokenizer.json"))
    check_tokenizer(vocab)
    check_math(vocab)
