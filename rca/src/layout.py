"""All portable evaluation paths. The archived evidence and recomputed output stay separate."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
INPUT = ROOT / 'results'
RESULTS = Path(os.environ.get("MR_RCA_REPLAY_DIR", INPUT)).resolve()
REPORT = ROOT / 'report.html'
