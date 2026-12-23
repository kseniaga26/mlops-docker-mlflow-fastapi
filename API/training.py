import subprocess
import sys
from pathlib import Path


def run_training() -> None:
    """Run the same pipeline as the training container without blocking the API."""
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "scripts.train"],
        cwd=root,
        check=True,
        timeout=1800,
    )
