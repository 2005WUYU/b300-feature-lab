"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：35B原索引的形状和精度保存在各个安全张量文件头中。
前因：只测虚构键名无法发现原始文件中混合精度、专家布局或共享分支的遗漏。
过程：遍历真实文件，复用训练加载器，沿非分片轴取小切片后逐字节反分片对照。
后果：无需设备或复制整份模型即可检查每个文本键及完整分片字节数。
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation")]

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ablation import MOE, TP
from b300_checkpoint import ASSETS, INDEX, Checkpoints, unshard
from b300_rl import clip_gradients
from b300_tp import PREFIX, copies, read_mesh_part

MODEL = ROOT / ".lab" / "models" / Path(MOE).name


def sample(name: str, x: torch.Tensor) -> torch.Tensor:
    """背景：单个专家张量就超过五亿个元素。
    前因：取错切片轴会丢掉本应验证的头序或专家序。
    过程：专家保留全部编号，列分片保留所有列，两个大词表按每片等距取行。
    后果：抽样和反分片可交换，包含分片起点与各个专家的真实值。
    """
    if ".mlp.experts." in name:
        return x[:, ::251, :4]
    if name in ("lm_head.weight", "embed_tokens.weight"):
        return x[::128, :8]
    if name.endswith(("out_proj.weight", "o_proj.weight")):
        return x[::127]
    if x.ndim == 2:
        return x[:, :8]
    return x


def verify_key(shard: safe_open, key: str, sizes: list[int], counts: list[int]) -> None:
    """背景：同一逻辑参数可能由四卡切分、复制或单卡持有。
    前因：只比较局部元素不能确认完整维度或词表头的独立性。
    过程：对照真实文件头和未缩小的本地形状，累计每卡字节，验证切片反变换。
    后果：既能发现切分顺序错误，也能发现精度、分片长度或共享专家归属错误。
    """
    name = key.removeprefix(PREFIX)
    source = shard.get_tensor(key)
    header = shard.get_slice(key)
    assert list(source.shape) == header.get_shape() and source.device.type == "cpu", f"{key}原始布局错误"
    pieces = [read_mesh_part(shard, key, rank) for rank in range(TP)]
    for rank, x in enumerate(pieces):
        if x is None:
            assert ".mlp.shared_expert" in name and int(name.split(".")[1]) % TP != rank, f"{key}错误缺片"
            continue
        sizes[rank] += x.nbytes
        counts[rank] += 1
        expected = list(x.shape)
        if name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
            expected[0] *= 2
        elif ".mlp.shared_expert" not in name and not name.endswith(("norm.weight", ".mlp.gate.weight")):
            axis = int(name.endswith((".out_proj.weight", ".o_proj.weight")))
            expected[axis] *= TP
        assert expected == header.get_shape() and x.dtype == source.dtype, f"{key}原始形状或精度不可恢复"
    result = unshard(name, [sample(name, x) if x is not None else None for x in pieces])
    reference = sample(name, source).contiguous()
    assert result.shape == reference.shape and result.dtype == reference.dtype, f"{key}切片布局不符"
    raw = result.view(torch.uint8)  # [N,B | 8192,16 | uint8 | 连续原始字节]
    want = reference.view(torch.uint8)  # [N,B | 8192,16 | uint8 | 文件原始字节]
    assert torch.equal(raw, want), f"{key}分片往返未逐位一致"


def verify_model() -> None:
    """背景：原模型由14个文件组成，还含未训练的视觉与多词预测参数。
    前因：只核对文本数目可能忽略其余键缺失或索引损坏。
    过程：逐文件核对键集合与精度分布，逐文本参数执行反分片测试。
    后果：报告实际检查的键数、每卡字节数及完整索引总量。
    """
    index = json.loads((MODEL / INDEX).read_text())
    mapping = index["weight_map"]
    sizes, counts = [0] * TP, [0] * TP
    types, total = Counter(), 0
    assert len(set(mapping.values())) == 14 and len(mapping) == 1811, "原始索引版本不符"
    for filename in sorted(set(mapping.values())):
        with safe_open(MODEL / filename, framework="pt", device="cpu") as shard:
            assert set(shard.keys()) == {k for k, v in mapping.items() if v == filename}, "索引与实际文件不一致"
            for key in shard.keys():
                total += shard.get_tensor(key).nbytes
                if key.startswith(PREFIX) or key == "lm_head.weight":
                    types[shard.get_slice(key).get_dtype()] += 1
                    verify_key(shard, key, sizes, counts)
                else:
                    assert key.startswith(("model.visual.", "mtp.")), f"意外的非文本权重{key}"
    assert types == {"BF16": 633, "F32": 60}, "原始文本权重精度统计不符"
    assert counts == [573] * TP and sizes == [17372518816] * TP, "各卡参数数量或字节数不符"
    assert total == index["metadata"]["total_size"], "张量总字节数与索引不符"
    print(json.dumps(dict(files=14, keys=len(mapping), text=types, total_bytes=total, shard_bytes=sizes)))


def verify_temperature(group: dist.ProcessGroup) -> None:
    """背景：四个词表分片分别使用已知常量分数。
    前因：只给随机选择调温而记录原分布对数概率会使重要性比值错误。
    过程：替代仅设备可用的矩阵乘，实际执行四进程选择、归约和概率计算。
    后果：贪心不调温，非贪心输出与对应温度的全词表解析式一致。
    """
    with patch.dict(sys.modules, {k: Mock() for k in ("causal_conv1d", "fla.modules.fused_norm_gate", "fla.ops.gated_delta_rule")}):
        from b300_rollout import SHARD, draw
    for greedy, temp in ((True, 2.0), (False, 0.5), (False, 1.0), (False, 2.0)):
        scores = torch.full((2, SHARD), float(group.rank()))
        with patch.object(torch, "mm", return_value=scores):
            chosen, logp = draw(torch.ones(2, 1), torch.ones(1, 1), group, greedy, temp)
        prob = (torch.arange(TP).float() / (1.0 if greedy else temp)).log_softmax(0)
        torch.testing.assert_close(logp, prob[chosen // SHARD] - math.log(SHARD))
        assert not greedy or (chosen == 3 * SHARD).all(), "贪心结果受温度影响"


def verify_rank(rank: int, folder: Path) -> None:
    """背景：四个CPU进程持有不同的词表行、专家及部分共享参数。
    前因：单进程反分片不能覆盖组内通信、重复版本与最佳链接切换。
    过程：按真实布局导出小模型两次，另以独立平方和校验分片和副本裁剪。
    后果：无需初始化任何设备即可覆盖实际写盘和多进程同步。
    """
    dist.init_process_group("gloo", init_method=(folder / "store").as_uri(), world_size=TP, rank=rank)
    try:
        group = dist.group.WORLD
        verify_temperature(group)
        args = argparse.Namespace(model_dir=folder, save_dir=folder / "checkpoints", save_best_only=True)
        state = Checkpoints(args)
        weights = {}
        with safe_open(folder / "mock.safetensors", framework="pt", device="cpu") as f:
            for key in f.keys():
                if not (key.startswith(PREFIX) or key == "lm_head.weight"):
                    continue
                name = key.removeprefix(PREFIX)
                x = f.get_tensor(key).chunk(TP)[rank] if ".mlp.experts." in key else read_mesh_part(f, key, rank)
                if x is not None:
                    weights[name] = x.contiguous() + 1
        for step, score in ((0, 0.4), (1, 0.5), (2, 0.5), (3, 0.3), (4, 0.6), (4, 0.6)):
            scores = dict(pass_at_1=score, novel_score=0.25)
            meta = state.request(step, "after", scores) if rank == 0 else None
            state.save(weights, group, meta)
        args = argparse.Namespace(model_dir=folder, save_dir=folder / "keep", save_best_only=False)
        state = Checkpoints(args)
        for step, score in ((1, 0.6), (2, 0.5)):
            scores = dict(pass_at_1=score, novel_score=None)
            state.save(weights, group, state.request(step, "after", scores) if rank == 0 else None)
        args = argparse.Namespace(model_dir=folder, save_dir=folder / "final", save_best_only=True)
        state = Checkpoints(args)
        state.save(weights, group, state.request(7, "after", None) if rank == 0 else None)
        grads = [(torch.tensor([rank + 1.], dtype=torch.bfloat16), 1),
                 (torch.tensor([3.]), copies("norm.weight", False)),
                 (torch.tensor([4. + rank // 2]), copies("layers.3.self_attn.k_proj.weight", False))]
        norm = clip_gradients(grads, group, math.sqrt(80) / 2)
        assert math.isclose(norm, math.sqrt(80), rel_tol=1e-6), "全局梯度平方和重复计入副本"
        assert float(grads[0][0]) == (rank + 1) / 2 and float(grads[1][0]) == 1.5, "各卡裁剪比例不一致"
        assert math.isclose(float(grads[2][0]), (4 + rank // 2) / 2), "KV副本没有缩放"
    finally:
        dist.destroy_process_group()


def verify_export(folder: Path) -> None:
    """背景：真实整模型导出超过70GB。
    前因：只写单个张量不能证明分片索引、附属文件和未参与训练的权重均正确。
    过程：构造覆盖各类切分的小模型，使用四进程实际导出，再用安全张量接口重读。
    后果：验证保存的是更新后的权重，原始非文本参数和配置逐字节保留。
    """
    data = {"lm_head.weight": torch.arange(32).bfloat16(), "mtp.norm.weight": torch.ones(4),
            "model.visual.pos_embed.weight": torch.zeros(2), PREFIX + "norm.weight": torch.ones(4).bfloat16()}
    shapes = {"layers.0.linear_attn.in_proj_qkv.weight": (8192, 4), "layers.0.linear_attn.A_log": (32,),
              "layers.0.linear_attn.conv1d.weight": (8192, 1, 4), "layers.0.linear_attn.out_proj.weight": (4, 32),
              "layers.3.self_attn.k_proj.weight": (512, 2048), "layers.3.mlp.experts.gate_up_proj": (8, 4, 2),
              "layers.1.mlp.experts.down_proj": (8, 2, 2), "embed_tokens.weight": (32, 4)}
    for i in range(TP):
        shapes[f"layers.{i}.mlp.shared_expert_gate.weight"] = (1, 4)
    for name, shape in shapes.items():
        dtype = torch.float32 if name.endswith("A_log") else torch.bfloat16
        data[PREFIX + name] = torch.randn(shape, dtype=dtype)
    save_file(data, folder / "mock.safetensors")
    (folder / INDEX).write_text(json.dumps(dict(weight_map={k: "mock.safetensors" for k in data})))
    assets = [pattern.replace("*", ".json") for pattern in ASSETS] + ["tokenizer_config.json"]
    for file in assets:
        (folder / file).write_text(file)
    mp.start_processes(verify_rank, args=(folder,), nprocs=TP, start_method="fork")
    output = folder / "checkpoints" / "best"
    assert output.resolve().name == "update-000004" and len(list(output.parent.glob("update-*"))) == 1, "择优错误"
    keep = folder / "keep"
    assert (keep / "best").resolve().name == "update-000001" and len(list(keep.glob("update-*"))) == 2, "多版本保留错误"
    final = json.loads((folder / "final" / "best" / "checkpoint_meta.json").read_text())
    assert final["update_step"] == 7 and final["eval_score"] is None, "无评估的最终检查点错误"
    meta = json.loads((output / "checkpoint_meta.json").read_text())
    assert meta["flags"]["save_best_only"] and meta["flags"]["model_dir"] == str(folder), "检查点选项不完整"
    assert meta["eval_score"] == 0.6 and meta["novel_score"] == 0.25 and meta["update_step"] == 4, "元数据错误"
    for file in assets + [INDEX]:
        assert (output / file).read_bytes() == (folder / file).read_bytes(), f"{file}没有保留"
    with safe_open(output / "mock.safetensors", framework="pt", device="cpu") as saved:
        for key, x in data.items():
            expected = x + 1 if key.startswith(PREFIX) or key == "lm_head.weight" else x
            assert torch.equal(saved.get_tensor(key), expected), f"{key}导出值错误"
    print("Gloo TP4 checkpoint, temperature and clipping OK")


if __name__ == "__main__":
    torch.set_num_threads(2)
    verify_model()
