"""
Rebuild Outputs/GastroAIR_Results.xlsx from whatever runs are on disk.

Safe to run at any time, including before the first run exists - sheets keep
their headers and carry a visible "no runs yet" note instead of failing. Run it
again after every batch of training and the workbook catches up on its own.

    python Codes/scripts/build_excel.py
    python Codes/scripts/build_excel.py --out /tmp/preview.xlsx
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis.excel_report import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
