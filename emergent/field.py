"""Blank field. Fixed Gray-Scott reaction-diffusion.

Rules are not learned. No facts are stored.
"""
from __future__ import annotations

import numpy as np


class Field:
    def __init__(self, n: int = 64, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.u = np.ones((n, n))
        self.v = np.zeros((n, n))
        # small noise only — no pattern seeded
        c = n // 2
        self.u[c - 4 : c + 4, c - 4 : c + 4] = 0.50
        self.v[c - 4 : c + 4, c - 4 : c + 4] = 0.25
        self.u += rng.normal(0, 0.02, self.u.shape)
        self.v += rng.normal(0, 0.02, self.v.shape)
        self.u = np.clip(self.u, 0, 1)
        self.v = np.clip(self.v, 0, 1)

    def step(self, f: float = 0.037, k: float = 0.060, du: float = 0.16, dv: float = 0.08) -> None:
        u, v = self.u, self.v
        lap_u = (
            np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u
        )
        lap_v = (
            np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) - 4 * v
        )
        uvv = u * v * v
        self.u = np.clip(u + du * lap_u - uvv + f * (1 - u), 0, 1)
        self.v = np.clip(v + dv * lap_v + uvv - (f + k) * v, 0, 1)
