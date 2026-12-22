"""Fine-tune a pretrained whole-image multi-label classifier."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_dl_multilabel.py"
    runpy.run_path(str(script), run_name="__main__")

