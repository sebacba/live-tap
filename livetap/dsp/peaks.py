"""Selección de picos de la ODF (onsets) en streaming."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Onset:
    t: float  # segundos (reloj de muestras)
    strength: float  # altura del pico sobre la mediana local


class OnsetPicker:
    """Pico local con 1 trama de lookahead.

    Umbral = mediana móvil * ``median_mult`` + ``delta`` * nivel reciente
    (máximo con decaimiento lento), más un piso absoluto. Separación mínima
    entre onsets ``min_gap_s``.
    """

    def __init__(
        self,
        frame_rate: float,
        median_s: float = 0.3,
        median_mult: float = 1.0,
        delta: float = 0.12,
        min_gap_s: float = 0.06,
        level_decay_s: float = 4.0,
        abs_floor: float = 1e-9,  # la ODF no tiene escala fija: el umbral es relativo
    ):
        n = max(3, int(round(median_s * frame_rate)))
        self._vals: deque[float] = deque(maxlen=n + 2)
        self._times: deque[float] = deque(maxlen=n + 2)
        self.median_mult = median_mult
        self.delta = delta
        self.min_gap_s = min_gap_s
        self.abs_floor = abs_floor
        self._decay = float(np.exp(-1.0 / (level_decay_s * frame_rate)))
        self.level = 0.0
        self._last_t = -np.inf
        self.last_threshold = 0.0

    def process(self, value: float, t: float) -> Onset | None:
        self.level = max(value, self.level * self._decay)
        self._vals.append(value)
        self._times.append(t)
        if len(self._vals) < 3:
            return None
        v2, v1, v0 = self._vals[-3], self._vals[-2], self._vals[-1]
        if not (v1 > v2 and v1 >= v0):
            return None
        med = float(np.median(np.fromiter(self._vals, dtype=float, count=len(self._vals) - 1)))
        thr = med * self.median_mult + self.delta * self.level + self.abs_floor
        self.last_threshold = thr
        t1 = self._times[-2]
        if v1 > thr and t1 - self._last_t >= self.min_gap_s:
            self._last_t = t1
            return Onset(t1, v1 - med)
        return None
