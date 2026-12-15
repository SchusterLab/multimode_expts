"""tests/labdev runs in the labdev engine's env (`uv run tools/test_labdev.py`), which has no labdev package installed:
labdev is the qubit-measurement checkout beside this repo, or $LABDEV_REPO. Append it, so this repo's own `experiments`
still wins over qubit-measurement's."""
import os
import sys
from pathlib import Path

_labdev = Path(os.environ.get("LABDEV_REPO", Path(__file__).resolve().parents[3] / "qubit-measurement"))
if (_labdev / "labdev" / "__init__.py").is_file() and str(_labdev) not in sys.path:
    sys.path.append(str(_labdev))
