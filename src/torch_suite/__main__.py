"""Allow ``python -m torch_suite``, which is also what torchrun starts."""

import sys

from torch_suite.cli import main

if __name__ == "__main__":
    sys.exit(main())
