"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：横向对比白盒V6与外部slime框架时，必须保证题目集合、提示格式与顺序完全一致。
前因：若两边使用不同提示模板、不同随机顺序或不同测试切分，耗时与准确率将失去可比性。
过程：按countdown_data.py相同种子、分桶与切分在纯CPU端导出训练与1024题测试JSONL。
后果：slime与白盒引擎消耗逐字相同的提示和标签，且零GPU占用。
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from ablation import MOE
from countdown_data import batches
from countdown_step import STEPS
from prepare_assets import LAB
from rewards import COUNTDOWN


def export_jsonl(args: argparse.Namespace) -> dict:
    """背景：slime通过JSONL读取prompt与label字段，关闭chat template即直喂原始提示。
    前因：白盒训练使用按提示词数分桶的批次顺序，测试固定为训练集后紧邻的1024题。
    过程：复用countdown_data.batches生成同源样本，还原逐字提示并附带数字、目标与去重标记。
    后果：写出train与test两份JSONL并返回精确统计供复核。
    """
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    schedule = batches(args, tokenizer)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / f"countdown_train_{args.steps}b_seed{args.seed}.jsonl"
    test_path = args.out_dir / f"countdown_test_{args.evaluate}.jsonl"
    train_count, test_count, novel_count = 0, 0, 0
    seen_test: set[int] = set()
    with train_path.open("w") as f_train, test_path.open("w") as f_test:
        for phase, bucket in schedule:
            if phase == "after":
                continue
            for index, ids, row, overlap in bucket:
                prompt = tokenizer.decode(ids, skip_special_tokens=False)
                record = {
                    "prompt": prompt,
                    "label": {"nums": row["nums"], "target": row["target"], "index": index, "overlap": overlap},
                    "metadata": {"index": index, "overlap": overlap, "prompt_tokens": len(ids)},
                }
                line = json.dumps(record, ensure_ascii=False) + "\n"
                if phase == "train":
                    f_train.write(line)
                    train_count += 1
                elif phase == "before" and index not in seen_test:
                    seen_test.add(index)
                    f_test.write(line)
                    test_count += 1
                    novel_count += int(not overlap)
    assert test_count == args.evaluate, f"导出测试题数不符{test_count}"
    assert train_count == args.steps * 8, f"导出训练题数不符{train_count}"
    return dict(train_path=str(train_path), test_path=str(test_path),
                train_questions=train_count, test_questions=test_count, test_novel=novel_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="纯CPU导出与白盒引擎同源的slime Countdown JSONL")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(MOE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--out-dir", type=Path, default=LAB / "tmp" / "slime_countdown")
    parser.add_argument("--steps", type=int, default=1024, help="导出批数，每批8题")
    parser.add_argument("--evaluate", type=int, default=1024, help="导出测试题数")
    parser.add_argument("--response", type=int, default=STEPS, help="回答长度上限用于校验容量")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--equations", action="store_true")
    summary = export_jsonl(parser.parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))
