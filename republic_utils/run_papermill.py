"""Run a set of notebooks via papermill from Python.

This script is a convenience helper: it tries to import papermill and execute
the same notebook list used by the shell script. It prints helpful messages
when papermill is not installed.

Usage:
  python republic_utils/run_papermill.py
"""
from __future__ import annotations
import sys
from pathlib import Path

NOTEBOOKS = [
    "01_setup_and_loading.ipynb",
    "02_data_transformation.ipynb",
    "03_deputy_analysis.ipynb",
    "04_president_analysis_updated.ipynb",
    "05_deputies_and_persons.ipynb",
]


def main() -> int:
    try:
        import papermill as pm
    except Exception:
        print("papermill is not installed in this Python environment.")
        print("Install it with: python -m pip install papermill")
        return 2

    kernel_name = None
    # Allow overriding kernel via environment variable KERNEL (default gensim_env)
    import os
    kernel_name = os.environ.get('KERNEL', 'gensim_env')

    for nb in NOTEBOOKS:
        p = Path(nb)
        if not p.exists():
            print(f"Skipping missing notebook: {nb}")
            continue
        out = p.with_suffix('.executed.ipynb')
        print(f"Executing {nb} -> {out} (kernel={kernel_name})")
        try:
            pm.execute_notebook(str(p), str(out), kernel_name=kernel_name)
        except Exception as e:
            print(f"papermill failed on {nb}: {e}")
            return 3

    print("Done: executed notebooks saved with suffix '.executed.ipynb'.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
