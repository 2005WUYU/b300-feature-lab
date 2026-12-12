"""Replay suspect shapes with constant and randomized inputs."""

if __package__:
    from .reference import run
else:
    from reference import run


def cases(case):
    for op, k, bits, fmt in [(1, 16, 16, 1), (3, 32, 8, 0), (3, 32, 8, 1)]:
        for mode in ("unity_positive", "unity_negative", "all"):
            case(op, 2, 128, k, bits, mode, seed=19, alternate=(fmt == 1 and bits == 8))
    for op, k, bits, fmt in [(1, 16, 16, 1), (3, 32, 8, 0), (3, 32, 8, 1)]:
        for n in [16, 32]:
            case(op, 2, n, k, bits, "all", seed=19, alternate=(fmt == 1 and bits == 8))
    for n in [16, 32]:
        for mode in ("unity_positive", "all"):
            case(5, 2, n, 96, 4, mode, seed=19)


if __name__ == "__main__":
    run(cases)
