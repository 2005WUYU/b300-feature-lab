"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：长程训练同时依赖题目切分、采样判分、更新调度和权重导出。
前因：只读代码无法确认跨进程顺序、尾批分母和复制梯度的实际处理。
过程：使用本地分词器、两个真实题集和四个Gloo进程，在CPU逐项核验。
后果：检查不启动训练设备，不写原模型或已有检查点。
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

from tokenizers import Tokenizer
import torch

from ablation import MOE
from check_v8_checkpoint_cpu import verify_export, verify_model
from b300_rl import advantages, learning_rate
from countdown_data import COT, EQUATIONS, EXAMPLES, GSM_TEST, GSM_TRAIN, QUESTIONS, batches, judge
from countdown_options import arguments, validate
from grpo_log import BATCH, evaluation, record_eval, schedule, training_options
from prepare_assets import LAB
from rewards import TEST, TRAIN

MODEL = LAB / "models" / Path(MOE).name


class Codec:
    """背景：运行时分词接口返回词号列表。前因：CPU测试只需要本地词表。
    过程：直接读取同一分词文件并适配返回值。后果：测试不加载模型或设备运行时。
    """

    def __init__(self) -> None:
        """背景：提示长度由真实词表决定。前因：字符数不等于词数。
        过程：读取本地词表。后果：所有测试使用相同编码。
        """
        self.codec = Tokenizer.from_file(str(MODEL / "tokenizer.json"))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """背景：批次按词数分桶。前因：多加特殊词会改变容量边界。
        过程：透传是否加特殊词的显式选项。后果：只返回整数编号。
        """
        return self.codec.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """背景：评分会在结束词处截断。前因：自动跳过会改变文本。
        过程：按调用者要求解码。后果：评分逻辑与生产路径一致。
        """
        return self.codec.decode(ids, skip_special_tokens=skip_special_tokens)


def options(flags: list[str]) -> argparse.Namespace:
    """背景：实跑使用命令行配置。前因：手写选项可能遗漏默认值。
    过程：走相同解析与核验流程。后果：覆盖旧命令和新开关。
    """
    parser = argparse.ArgumentParser()
    arguments(parser, 1e-6)
    args = parser.parse_args(flags)
    validate(args)
    return args


def verify_datasets(tok: Codec) -> None:
    """背景：三种Countdown提示必须使用相同题目和真实切分。
    前因：等长分桶不能改变首轮选题，长回答的结束位置也必须准确。
    过程：核对模板、同种子批次、训练评分、尾批及去重统计。
    后果：能发现默认提示变化、重叠误判和把格式奖励计作命中的问题。
    """
    baseline = []
    for mode, template in (([], EXAMPLES), (["--equations"], EQUATIONS), (["--cot"], COT)):
        args = options(mode + ["--evaluate", str(TEST)])
        jobs = batches(args, tok)
        train = [batch for phase, batch in jobs if phase == "train"]
        tests = [row for phase, batch in jobs if phase == "before" for row in batch]
        assert len(train) == 8 and len(tests) == TEST and sum(not r[3] for r in tests) == 917, "原留出切分改变"
        assert sorted(r[0] for r in tests) == list(range(TRAIN, TRAIN + TEST)), "测试索引不完整"
        indices = [[r[0] for r in b] for b in train]
        assert not baseline or baseline == indices, "提示替换改变选题顺序"
        baseline = indices
        for b in train:
            assert len(b) == QUESTIONS and len({len(r[1]) for r in b}) == 1, "训练批次大小或长度错误"
            assert tok.decode(b[0][1]).startswith(template) and len(b[0][1]) + args.response <= args.capacity, "提示错误"
        print("Countdown", mode, len(tests), len(train[0][0][1]), baseline[0])
    batch = [(TRAIN + i, [], dict(nums=[3, 8, 12], target=12), i == 1) for i in range(2)]
    right = tok.encode("12-8=4. <answer>(12-8)*3</answer>")
    wrong = tok.encode("<answer>12+8+3</answer>")
    words = torch.tensor([(ids + [248044] * 64)[:64] for ids in [right, wrong] * 32])
    items, _, _ = judge(tok, words, batch, True, 248044)
    assert [x["reward"] for x in items] == [1.0, 0.1] and items[0]["length"] == len(right), "算式判分或截断错误"
    metrics = evaluation(items, options(["--max-eval-prompts", "2"]))
    assert metrics["pass_at_1"] == 0.5 and metrics["novel_score"] == 1.0, "精确判分分母错误"


def verify_gsm(tok: Codec) -> None:
    """背景：官方训练集7473题，测试集1319题。
    前因：多轮训练不能消耗测试行，贪心尾批的复制行也不能进入分母。
    过程：训练超过一轮，用标准数值构造真实测试集的满分回答并检查井号终止。
    后果：验证完整行号、等长分桶、训练优势、测试计分与容量约束。
    """
    args = options(["--task", "gsm8k", "--capacity", "768", "--response", "384", "--steps", "1200",
                    "--evaluate", str(GSM_TEST), "--adv-mode", "dr_grpo"])
    jobs = batches(args, tok)
    train = [b for phase, b in jobs if phase == "train"]
    assert len(train) == 1200 and len(train) * QUESTIONS > GSM_TRAIN, "未跨轮训练"
    assert all(len(b) == QUESTIONS and all(0 <= r[0] < GSM_TRAIN for r in b) for b in train), "训练索引错误"
    assert all(len({len(r[1]) for r in b}) == 1 and len(b[0][1]) <= 384 for _, b in jobs), "提示长度越界"
    assert [b for phase, b in jobs if phase == "before"] == [b for phase, b in jobs if phase == "after"], "前后测不一致"
    items = []
    for phase, b in jobs:
        if phase != "before":
            continue
        rows = []
        for _, _, row, _ in b:
            number = row["answer"].rpartition("####")[2].strip()
            ids = tok.encode(f"work\n<answer>{number}</answer>\nNext")
            rows.append((ids + [248044] * 32)[:32])
        words = torch.tensor(rows + [rows[0]] * (BATCH - len(rows)))
        items.extend(judge(tok, words, b, True, 248044, "gsm8k")[0])
    scores = evaluation(items, args)
    assert scores["total"] == GSM_TEST and scores["pass_at_1"] == 1.0, "GSM8K测试精确判分错误"
    batch = [(i, [], dict(answer="work\n#### 1,200"), False) for i in range(QUESTIONS)]
    valid = tok.encode("#### 1200\nnext")
    invalid = tok.encode("#### 1,201")
    words = torch.tensor([(ids + [248044] * 32)[:32] for ids in [valid, invalid] * 32])
    _, lengths, adv = judge(tok, words, batch, False, 248044, "gsm8k", "dr_grpo")
    assert torch.equal(adv, torch.tensor([0.5, -0.5] * 32)) and max(lengths) < 32, "GSM8K训练奖励或优势错误"
    pending = []
    row = dict(items=items[:100], phase="after", version=10)
    assert record_eval(pending, row, args) is None, "不完整评估提前触发保存"
    row["items"] = items[100:]
    assert record_eval(pending, row, args) == scores and not pending, "完整评估没有清空累计值"
    print("GSM8K", len(train), scores)


def verify_math() -> None:
    """背景：同分组不提供梯度，跨批调度使用实际更新次数。
    前因：除以样本标准差或把空批当作更新会偏移整条曲线。
    过程：用不对称奖励、同分小数、已知余弦端点和跳步记录做独立核对。
    后果：验证默认路径及新参数的数值和时间顺序。
    """
    args = options([])
    assert (args.capacity, args.response, args.task, args.adv_mode) == (256, 32, "countdown", "grpo"), "原模式默认值改变"
    assert args.save_dir is None and args.temperature == 1 and args.lr_schedule == "constant", "原训练行为改变"
    assert not any([args.cot, args.grad_clip, args.warmup_updates, args.min_lr]), "优化选项必须显式启用"
    assert not training_options(args), "默认账本不应增加训练选项"
    rewards = torch.tensor([[0., 0., 0., 1.], [1., 1., 1., 1.]])
    centered = torch.tensor([[-0.25, -0.25, -0.25, 0.75], [0., 0., 0., 0.]])
    assert torch.equal(advantages(rewards, "dr_grpo"), centered), "去标准差优势错误"
    assert torch.allclose(advantages(rewards), centered / math.sqrt(3 / 16)), "原总体标准差优势错误"
    assert not advantages(torch.full((8, 8), 0.1), "dr_grpo").any(), "同分小数残差没有清零"
    rates = [learning_rate(i, 6, 1., "cosine", 2, 0.2) for i in range(1, 7)]
    expected = [0.5, 1., 0.6 + 0.2 * math.sqrt(2), 0.6, 0.6 - 0.2 * math.sqrt(2), 0.2]
    assert all(math.isclose(x, y) for x, y in zip(rates, expected, strict=True)), "预热或余弦调度错误"
    assert [learning_rate(i, 3, 1.) for i in range(1, 4)] == [1., 1., 1.], "默认学习率改变"
    assert [learning_rate(i, 2, 1., "cosine") for i in (1, 2)] == [1., 0.], "无预热首尾错误"
    args = options(["--steps", "3", "--updates", "2", "--eval-every", "1", "--max-eval-prompts", "1"])
    records, phases = [], []
    for phase, b in schedule([("before", [])] + [("train", [i]) for i in range(3)], records, args):
        phases.append(phase)
        if phase == "train":
            i = b[0]
            records.append(dict(phase=phase, updated=i > 0, version=max(i - 1, 0), optimizer_step=i))
    assert phases == ["before", "train", "train", "update-1", "train", "after"], "跳步错误触发评估"
    args = options(["--steps", "2", "--eval-every", "1", "--max-eval-prompts", "1"])
    records, phases = [], []
    for phase, b in schedule([("before", []), ("train", [0]), ("train", [1])], records, args):
        phases.append(phase)
        if phase == "train":
            records.append(dict(phase=phase, updated=True, version=b[0], optimizer_step=b[0] + 1))
    assert phases == ["before", "train", "update-1", "train", "after"], "最后一批不应重复中测"
    assert args.evaluate == training_options(args)["max_eval_prompts"] == 1, "单独指定上限未启用评估"
    assert options(["--evaluate", "100", "--max-eval-prompts", "7"]).evaluate == 7, "评估上限没有生效"
    assert not options(["--no-save-best-only"]).save_best_only, "保留全部检查点开关失效"
    print("GRPO, Dr.GRPO, LR", rates)


def verify_attention() -> None:
    """背景：256词以外的预填充需使用原生因果注意力。
    前因：错误缓存跨度和掩码会漏掉末尾位置，手写短提示核仅支持设备端。
    过程：隔离线性注意力依赖，用CPU版SDPA比较整段参考和末词增量解码。
    后果：三种容量均实际写入最后一格，未调用设备算子。
    """
    with patch.dict(sys.modules, {k: Mock() for k in ("causal_conv1d", "fla.modules.fused_norm_gate", "fla.ops.gated_delta_rule")}):
        from b300_infer import full_attention
    rng = torch.Generator().manual_seed(7)
    w = {key + "_proj.weight": torch.randn(n, 8, dtype=torch.bfloat16, generator=rng) / 8
         for key, n in (("q", 512), ("k", 256), ("v", 256))}
    w["q_norm.weight"] = w["k_norm.weight"] = torch.zeros(256, dtype=torch.bfloat16)
    w["o_proj.weight"] = torch.randn(8, 256, dtype=torch.bfloat16, generator=rng) / 8
    for cap in (256, 512, 768):
        x = torch.randn(1, cap, 8, dtype=torch.bfloat16, generator=rng)
        c, s = x.new_ones(cap, 64), x.new_zeros(cap, 64)
        ref = full_attention(x, w, "", c, s, None, None, capacity=cap)
        cache = {}
        full_attention(x[:, :-1], w, "", c[:-1], s[:-1], cache, None, prefill=object() if cap > 256 else None, capacity=cap)
        last = full_attention(x[:, -1:], w, "", c[-1:], s[-1:], cache, torch.tensor([cap - 1]), capacity=cap)
        assert cache[""][0].shape == (1, 1, cap, 256), "缓存容量错误"
        torch.testing.assert_close(last, ref[:, -1:], rtol=0.01, atol=0.001)
    print("CPU attention 256, 512, 768 OK")


def verify_training() -> None:
    """背景：长批次拆分后各微批有效词数并不相等。
    前因：对微批分别归一化或推进优化器会改变总梯度。
    过程：用CPU标量模型和解析梯度代替设备主干与词表核，核对空批和更新批。
    后果：两种优化器的调度分支均只在有效批写入新学习率。
    """
    with patch.dict(sys.modules, {k: Mock() for k in ("causal_conv1d", "fla.modules.fused_norm_gate", "fla.ops.gated_delta_rule")}):
        import b300_train as train

    def policy(h: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, old: torch.Tensor, adv: torch.Tensor,
               group: object, cfg: object, total: int) -> tuple:
        """背景：每批有3072个有效词。前因：各段长度不同。
        过程：每词贡献同一标量。后果：两路梯度总和均等于1。
        """
        assert total == 3072 and len(h) == len(labels) == len(adv), "有效词分母或对齐错误"
        g = adv / total
        return old * 2, g[:, None], g.sum().unsqueeze(0)

    def apply(w: dict, group: object, optimizer: object, dw: torch.Tensor, pair: object, trace: bool, clip: float) -> tuple:
        """背景：仅更新一次。前因：设备更新核不在CPU执行。
        过程：核对累计梯度并推进步号。后果：可检测多次更新或漏加微批。
        """
        assert torch.allclose(dw, torch.ones_like(dw)), "词表梯度没有按有效词数累计"
        assert torch.allclose(w["embed_tokens.weight"].grad, torch.ones(1), atol=0.005), "主干梯度累计错误"
        if isinstance(optimizer, train.WireAdam):
            optimizer.step += 1
        else:
            master = optimizer.param_groups[0]["params"][0]
            master.grad = torch.ones_like(master)
            optimizer.step()
        return 4.0, 2.0

    mesh = train.Mesh(None, [], {}, training=True)
    for seq in (172, 511, 767):
        for fast in (False, True):
            opt = Mock(spec=train.WireAdam, step=0, lr=0.5) if fast else torch.optim.AdamW([torch.ones(1)], lr=0.5)
            weights = {"embed_tokens.weight": torch.ones(1, requires_grad=True), "lm_head.weight": torch.ones(1)}
            prompt = torch.ones((64, seq - 63), dtype=torch.long)
            words = torch.ones((64, 64), dtype=torch.long)
            lengths = torch.tensor([32] * 32 + [64] * 32)
            with patch.object(train, "forward", cpu_hidden), patch.object(train, "policy_head", policy), patch.object(train, "apply_tp", apply):
                for signal in (0., 1.):
                    row = train.train_tp(weights, {}, None, opt, prompt, words, words.float(), lengths,
                                         torch.full((64,), signal), mesh, grad_clip=1., lr=0.25)
                    assert row["optimizer_step"] == int(signal) and row["active"] == 3072, "更新次数错误"
                    assert (opt.lr if fast else opt.param_groups[0]["lr"]) == (0.25 if signal else 0.5), "学习率不同步"
    print("CPU training 172, 511, 767 OK")


def cpu_hidden(ids: torch.Tensor, w: dict, cfg: dict, group: object, plan: object) -> torch.Tensor:
    """背景：激活内存按行数增长。前因：长批不能整体送入专家核。
    过程：用单个参数计算可求导隐藏值并检查每批行数。后果：CPU可检查实际拆批边界。
    """
    assert ids.numel() <= 16384, "训练微批行数超限"
    return (w["embed_tokens.weight"] * ids.unsqueeze(-1)).bfloat16()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=LAB / "tmp") as temp:
        verify_export(Path(temp))
    verify_model()
    verify_math()
    with patch.object(torch.cuda, "is_available", return_value=False):
        verify_training()
    verify_attention()
    tokenizer = Codec()
    verify_datasets(tokenizer)
    verify_gsm(tokenizer)
