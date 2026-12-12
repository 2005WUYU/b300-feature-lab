"""Probe K96 descriptors across a 128-byte boundary."""

if __package__:
    from .reference import run
else:
    from reference import run


def cases(case):
    for g in (1, 2):
        for offset in (0, 8, 32, 48):
            case(5, g, 128, 96, 4, "all", tail=offset)


if __name__ == "__main__":
    run(cases, wrap=True, check_eof=False)
