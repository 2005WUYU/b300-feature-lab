"""Cover dense, sparse, scaled and TMEM inputs, plus deliberate faults."""

if __package__:
    from .reference import run
else:
    from reference import run


def cases(case):
    shapes = [
        (0, 16, 16),
        (1, 16, 16),
        (2, 32, 8),
        (3, 32, 8),
        (4, 32, 8),
        (5, 64, 4),
        (5, 96, 4),
        (6, 64, 4),
        (7, 32, 16),
        (8, 64, 8),
        (9, 64, 8),
        (10, 128, 4),
        (11, 128, 4),
    ]
    for g in (1, 2):
        for op, k, bits in shapes:
            for n in (8 * g, 64, 128, 256):
                case(op, g, n, k, bits, "all")
            if g == 2:
                case(op, g, 128, k, bits, "all", 1)
            if op in (0, 1, 2, 3, 4, 7, 8, 9):
                case(op, g, 128, k, bits, "all", alternate=True)
        for defect, op, k, bits in [
            ("tail", 5, 96, 4),
            ("sf", 5, 96, 4),
            ("meta", 10, 128, 4),
            ("row", 0, 16, 16),
        ]:
            for typ in ("unity", "vary"):
                case(op, g, 128, k, bits, typ + "_" + defect, tail=0 if defect == "tail" else 8)
        for offset in (4, 12, 16, 20, 24, 28, 32, 48):
            case(5, g, 128, 96, 4, "vary_tail", tail=offset)
        for offset in (8, 32):
            case(5, g, 128, 96, 4, "vary_erase", tail=offset)


if __name__ == "__main__":
    run(cases)
