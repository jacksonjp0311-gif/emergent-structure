"""Measure whether structure appeared and persisted.

Bar is high enough that a dying perturbation does not count.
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
    appeared = mean_var > 0.01 and drift < mean_var * 0.25
    return {
        "seed": seed,
        "steps": steps,
        "mean_var": round(mean_var, 5),
        "drift": round(drift, 5),
        "appeared": appeared,
        "note": "pattern persisted" if appeared else "no persistent structure",
    }
