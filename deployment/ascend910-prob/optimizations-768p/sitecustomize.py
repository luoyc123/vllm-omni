"""Load the existing experimental compatibility layer, then stage release."""

import importlib.util
import os
import sys
from pathlib import Path

base_path = str(Path(__file__).resolve().parent.parent / "compat/sitecustomize.py")
spec = importlib.util.spec_from_file_location("_h3_base_sitecustomize", base_path)
if spec is None or spec.loader is None:
    raise ImportError(base_path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from prob_stage_release import install

install()
