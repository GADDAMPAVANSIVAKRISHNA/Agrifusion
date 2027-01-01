"""Allow `python -m agrifusion_feature_adapter ...` execution."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
