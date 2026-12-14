"""Shared CSV selection and smoothing for the gamma comparison figures."""

import csv
from pathlib import Path

import numpy as np


def read(path: str | Path, max_steps: int) -> list[dict[str, str]]:
    """Read progress through the selected step, including the 1% rollout margin."""
    with open(path, newline="", encoding="utf-8") as stream:
        return [
            row for row in csv.DictReader(stream)
            if int(row["global_step"]) <= max_steps * 1.01
        ]


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean padded with the first value, preserving the input length."""
    if w <= 1 or len(y) < w:
        return y
    padded = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(padded, np.ones(w) / w, mode="valid")
