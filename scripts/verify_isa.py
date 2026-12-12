#!/usr/bin/env python3
"""Verify GPU machine code. The package exports the historical Python API."""

import os
import sys

if __package__:
    from .isa_checks import *  # noqa: F401,F403
else:
    # Direct script execution and importlib loading by file path.
    _directory = os.path.dirname(os.path.abspath(__file__))
    if _directory not in sys.path:
        sys.path.insert(0, _directory)
    from isa_checks import *  # noqa: F401,F403


if __name__ == "__main__":
    sys.exit(main())
