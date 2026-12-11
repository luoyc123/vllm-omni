"""Reuse v0.6 compatibility hooks and install sequential residency."""
import importlib.util
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[2]
path = project / 'compat/sitecustomize.py'
spec = importlib.util.spec_from_file_location('_h3_base_sitecustomize', path)
if spec is None or spec.loader is None:
    raise ImportError(path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
if not getattr(base, 'skip_service', False):
    sys.path.insert(0, str(project / 'optimizations-768p'))
    from prob_residency import install
    install()
