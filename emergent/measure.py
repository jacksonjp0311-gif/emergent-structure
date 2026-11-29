"""Measure whether structure appeared and persisted.

Structure here: spatial variance that stays above noise and is stable
across the last window. Not a stored fact. Not a lookup.
"""
from __future__ import annotations

import numpy as np

from .field import Field


def run(steps: int = 800, n: int = 64, seed: int = 0, f: float = 0.037, k: float = 0.060) -> dict:
    field = Field(n=n, seed=seed)
    vars_ = []
    for _ in range(steps):
        field.step(f=f, k=k)
        vars_.append(float(np.var(field.v)))
    tail = vars_[-50:]
    mean_var = float(np.mean(tail))
    drift = float(np.std(tail))
    # uniform noise start is ~0; a pattern holds variance and low drift
    appeared = mean_var > 0.002 and drift < mean_var * 0.5
    return {
        "seed": seed,
        "steps": steps,
        "mean_var": round(mean_var, 5),
        "drift": round(drift, 5),
        "appeared": appeared,
        "note": "pattern persisted" if appeared else "no persistent structure",
    }
