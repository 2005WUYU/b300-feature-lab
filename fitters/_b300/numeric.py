"""Normalize incomplete probe tables and distinguish missing data from zero."""

import math


def _obj(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _number(value):
    if type(value) in (float, int) and math.isfinite(value):
        return value
    return None


def _finite_input(value):
    """Sanitize non-finite input even in tables forwarded without arithmetic."""
    if isinstance(value, dict):
        return {key: _finite_input(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_finite_input(val) for val in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _positive(*values):
    return next((v for v in values if _number(v) is not None and v > 0), None)


def _ratio(num, den):
    return _number(num / den) if _number(num) is not None and _positive(den) else None


def _peak(*values):
    return max((v for v in values if _positive(v)), default=None)
