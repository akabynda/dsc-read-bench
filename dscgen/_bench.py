"""The benchmark's own modules, imported unchanged from the repository root."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import generator  # noqa: E402
import render  # noqa: E402

PROTOCOL = REPO / "protocol" / "default.yaml"

__all__ = ["REPO", "PROTOCOL", "generator", "render"]
