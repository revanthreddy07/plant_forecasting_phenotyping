"""Synthetic phenotyping data with the same layout as the real table.

Lets anyone run the full pipeline (and the tests) without access to the
unpublished IPK data set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(traits: list[str], n_genotypes: int = 6, plants_per_group: int = 8,
                   day_start: int = 8, day_end: int = 63, stress_day: int = 40,
                   missing_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = np.arange(day_start, day_end + 1)
    genos = ["Barke"] + [f"GENO_{i}" for i in range(1, n_genotypes)]
    D = len(traits)
    loadings = rng.normal(size=(3, D))                 # growth, greenness, noise factors -> traits
    loadings[0] = np.abs(loadings[0]) + 0.5
    rows = []
    pid = 0
    for gi, g in enumerate(genos):
        rate = 0.12 + 0.03 * rng.standard_normal()
        mid = 35 + 3 * rng.standard_normal()
        for tr in ["control", "stress"]:
            for _ in range(plants_per_group):
                pid += 1
                r = rate * np.exp(0.05 * rng.standard_normal())
                growth = 1 / (1 + np.exp(-r * (days - mid)))
                green = np.zeros_like(growth)
                if tr == "stress":
                    after = np.clip(days - stress_day, 0, None)
                    growth = growth * np.exp(-0.015 * (1 + 0.3 * gi / n_genotypes) * after)
                    green = -0.04 * after
                walk = np.cumsum(0.05 * rng.standard_normal(len(days)))
                F = np.vstack([growth * 4, green + 0.3 * walk, 0.1 * rng.standard_normal(len(days))])
                X = F.T @ loadings + 10 + 0.05 * rng.standard_normal((len(days), D))
                for t, d in enumerate(days):
                    if rng.random() < missing_rate:
                        continue
                    rows.append({"PlantID": f"P{pid:04d}", "Day Id": int(d),
                                 "Genotype (Linie)": g, "Treatment": tr,
                                 **{k: float(X[t, j]) for j, k in enumerate(traits)}})
    return pd.DataFrame(rows)
