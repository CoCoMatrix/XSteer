"""Run Zero-WAM evaluation for robocasa_gr1."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from evaluation.cli import main
    main("robocasa_gr1")
