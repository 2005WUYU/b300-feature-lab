"""Explore candidate K96 tail offsets."""

if __package__:
    from .reference import run
else:
    from reference import run


def cases(case):
    for g in (1, 2):
        for offset in (0, 4, 8, 12, 16, 20, 24, 28, 32, 48):
            case(5, g, 128, 96, 4, "all", tail=offset)


if __name__ == "__main__":
    run(cases, check_eof=False)
