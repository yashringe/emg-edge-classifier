"""Run the full pipeline: python scripts/run_pipeline.py --out build/pipeline"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emg_edge.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
