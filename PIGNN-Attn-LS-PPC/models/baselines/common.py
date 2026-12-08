"""Shared loader for the interpretable baselines (linear regression, decision trees).

All baselines work on one compressed archive produced by ``extract_opf_arrays.py``:
per-bus active/reactive loads and per-generator optimal active power for the
OPFData case118 train/val/test splits, plus the static grid data needed to
derive generator costs and graph distances.
"""
import os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_ARRAYS = os.path.join(REPO, 'opfdata', 'case118_arrays.npz')
DEFAULT_OUT = os.path.join(REPO, 'results', 'baselines')


def load_arrays(path=None):
    """Return the arrays archive as a dict-like object (same keys used by every baseline)."""
    path = path or os.environ.get('OPF_ARRAYS', DEFAULT_ARRAYS)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found; run models/baselines/extract_opf_arrays.py first')
    return np.load(path)


def out_dir():
    d = os.environ.get('BASELINE_OUT', DEFAULT_OUT)
    os.makedirs(d, exist_ok=True)
    return d
