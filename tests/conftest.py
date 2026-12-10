import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# Same layout the scripts assume: ds_to_ps (DS→PS converter) and the phase packages.
for p in (SRC / "ds_to_ps", SRC / "phase1_generator", SRC / "phase2_audit", SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
