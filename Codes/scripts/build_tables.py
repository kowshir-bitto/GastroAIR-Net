"""
Rebuild T3, T4 and T6 from whatever runs are on disk.

Reads Outputs/registry.csv and Outputs/runs/*/metrics.json only, so it is safe
to run at any time - including before the first external-dataset run exists, in
which case those T6 rows say "not available" and keep their caveats. Writes CSV
and booktabs LaTeX into Outputs/tables/, plus table_decisions.json with every
choice a reviewer could challenge.

    python Codes/scripts/build_tables.py
    python Codes/scripts/build_tables.py --variant swin_tiny --sort macro_f1
    python Codes/scripts/build_tables.py --out-dir /tmp/preview
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis.result_tables import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
