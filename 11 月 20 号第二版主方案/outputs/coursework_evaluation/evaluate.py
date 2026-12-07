"""Compatibility CLI; implementation lives in experiments.coursework_evaluation."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    runpy.run_module("experiments.coursework_evaluation", run_name="__main__")
