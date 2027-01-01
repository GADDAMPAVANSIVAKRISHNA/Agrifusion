"""Allow `python -m agrifusion_inference_engine ...` execution."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
