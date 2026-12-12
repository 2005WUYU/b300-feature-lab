#!/usr/bin/env python3
"""Read-only validation of the December 12 B300 audit (1051)."""
import argparse
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True

if __package__:
    from .calibration_checks import validate
else:
    from calibration_checks import validate


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线校验 B300 1051 模型，不执行数据包中的代码。")
    parser.add_argument("path", type=Path, help="完整交付根目录、1051 运行目录或单独的 model 目录")
    parser.add_argument("--raw", action="store_true", help="从完整数据包的二进制时钟、事件和原子记录复算")
    args = parser.parse_args(argv)
    try:
        print(validate(args.path, raw=args.raw))
    except (OSError, ValueError, LookupError, AttributeError, TypeError,
            ArithmeticError, RuntimeError, csv.Error) as exc:
        print(f"校验失败 [{args.path}] {type(exc).__name__} {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
