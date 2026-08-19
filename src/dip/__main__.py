"""Allow running DIP SDK as: python -m dip <command>."""
import sys
from .cli import main

sys.exit(main())
