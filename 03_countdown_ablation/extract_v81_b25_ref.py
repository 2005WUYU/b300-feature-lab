"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：V8.1的前23行是评估，第24行同分，第25行才推进AdamW。
前因：日志行号、训练批号与更新号不同，直接取第25个训练批会选错权重版本。
过程：从文件开头核对更新顺序、有效长度、轨迹摘要和完整精度的数值。
后果：M1可用固定的输入标识与更新指标对账，清单不包含时间或本机路径。
"""

import argparse
import hashlib
import json
from pathlib import Path

RUN = "35b-loop-ztml5jot"
BATCHES = Path(__file__).resolve().parents[1] / ".lab" / "runs" / RUN / "batches.jsonl"
LINE = 25
EXPECTED = dict(loss=-0.010432248935103416, global_l2=0.29113712906837463,
                drift_mean=0.04022504761815071, active=20067, learning_rate=1.2e-8)
ITEMS_SHA256 = "aaacaa201fd3c93f50cebc398013627f69198dd42089acffa20bebab1efaee5a"


def reference(path: Path) -> dict:
    """背景：第2个训练批包含8题各8条回答。前因：只看均值不能辨别回答错位或提前更新。
    过程：只读前25行，核对版本、分母和有序回答摘要，逐字段比对原始数值。
    后果：截短或被改动的记录在写清单前失败，返回值直接取自实测行。
    """
    batch = 0
    with path.open(encoding="utf-8") as stream:
        for number in range(1, LINE + 1):
            line = stream.readline()
            if not line:
                raise ValueError(f"日志缺少第{number}行")
            row = json.loads(line)
            batch += int(row["phase"] == "train")
            if row["version"] != 0 or (number < LINE and (row.get("updated") or row.get("optimizer_step", 0) != 0)):
                raise ValueError(f"第{number}行已出现更新或版本变化")
    if row["phase"] != "train" or batch != 2 or row["updated"] is not True or row["optimizer_step"] != 1:
        raise ValueError("第25行必须是第2个训练批和第1次更新")
    for key, expected in EXPECTED.items():
        if row[key] != expected:
            raise ValueError(f"{key}实测{row[key]}与V8.1参考值{expected}不符")
    items = row["items"]
    if len(items) != 64 or sum(item["length"] for item in items) != row["active"]:
        raise ValueError("64条回答的有效词数与损失分母不符")
    encoded = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    if digest != ITEMS_SHA256:
        raise ValueError("题序、回答、长度或奖励与原记录不一致")
    fields = ("version", "optimizer_step", "width", "microbatches", "active", "loss", "grad_norm",
              "global_l2", "drift_mean", "drift_max", "outside")
    result = {key: row[key] for key in fields}
    result.update(run=RUN, line=LINE, train_batch=batch, lr=row["learning_rate"], items_sha256=digest,
                  question_indices=[item["index"] for item in items[::8]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对V8.1首次更新并输出M1回放参考清单")
    parser.add_argument("--batches", type=Path, default=BATCHES)
    parser.add_argument("--output", type=Path, help="指定时另存一份清单")
    args = parser.parse_args()
    manifest = json.dumps(reference(args.batches), sort_keys=True, indent=2, allow_nan=False)
    if args.output is not None:
        if args.output.resolve() == args.batches.resolve():
            parser.error("清单不能覆盖源日志")
        args.output.write_text(manifest + "\n", encoding="utf-8")
    print(manifest)
