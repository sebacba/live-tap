"""Estimación de tempo por autocorrelación de la ODF (el "supervisor")."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TempoEstimate:
    bpm: float
    period: float  # segundos por negra
    confidence: float  # 0..1 (periodicidad de la ODF al período elegido)


class TempoEstimator:
    """Autocorrelación de los últimos ``window_s`` segundos de ODF.

    Cada candidato de período T se puntúa con un peine armónico
    (T, 2T, 4T) multiplicado por un sesgo log-gaussiano centrado en
    ``bias_bpm``. El peine favorece pulsos que además encajan con un compás
    de 4 negras; el sesgo resuelve la ambigüedad de octava (60/120/240).
    """

    def __init__(
        self,
        frame_rate: float,
        window_s: float = 6.0,
        bpm_min: float = 50.0,
        bpm_max: float = 220.0,
        bias_bpm: float = 120.0,
        bias_octaves: float = 1.0,
        comb_weights: tuple[float, float, float] = (1.0, 0.5, 0.25),
        min_fill_s: float = 2.5,
        octave_contrast: float | None = 0.15,
    ):
        self.octave_contrast = octave_contrast
        self.octave_corrected = False
        self.frame_rate = frame_rate
        self.n = int(round(window_s * frame_rate))
        self._buf = np.zeros(self.n, dtype=np.float64)
        self._i = 0
        self._count = 0
        self.min_fill = int(round(min_fill_s * frame_rate))
        self.bias_bpm = bias_bpm
        self.bpm_grid = np.arange(bpm_min, bpm_max + 1e-9, 0.25)
        self.lags = 60.0 * frame_rate / self.bpm_grid
        self.bias = np.exp(-0.5 * (np.log2(self.bpm_grid / bias_bpm) / bias_octaves) ** 2)
        self.comb_weights = np.asarray(comb_weights, dtype=float)
        self.last: TempoEstimate | None = None
        self.last_scores: np.ndarray | None = None

    def push(self, value: float) -> None:
        self._buf[self._i] = value
        self._i = (self._i + 1) % self.n
        self._count += 1

    def history(self) -> np.ndarray:
        n = min(self._count, self.n)
        if self._count < self.n:
            return self._buf[:n].copy()
        return np.concatenate((self._buf[self._i :], self._buf[: self._i]))

    def estimate(self) -> TempoEstimate | None:
        x = self.history()
        n = len(x)
        if n < self.min_fill or not np.any(x):
            return None
        x = x - x.mean()
        nfft = 1 << int(np.ceil(np.log2(2 * n)))
        X = np.fft.rfft(x, nfft)
        r = np.fft.irfft(X * np.conj(X), nfft)[:n]
        if r[0] <= 1e-12:
            return None
        # Autocorrelación insesgada (compensa que hay menos solapamiento en lags largos).
        overlap = np.maximum(n - np.arange(n), 0.25 * n)
        r = (r / overlap) / (r[0] / n)
        idx = np.arange(n)
        raw = np.zeros_like(self.lags)
        wsum = np.zeros_like(self.lags)
        for k, w in zip((1, 2, 4), self.comb_weights):
            lag = self.lags * k
            ok = lag < n - 1
            raw[ok] += w * np.interp(lag[ok], idx, r)
            wsum[ok] += w
        raw = np.where(wsum > 0, raw / np.maximum(wsum, 1e-9), 0.0)
        scores = raw * self.bias
        i = int(np.argmax(scores))
        # Corrección de octava: si la periodicidad al doble del período es
        # claramente mayor que al período elegido (patrón fuerte-débil, típico
        # de corcheas con acento en la negra), el pulso real es 2T.
        # Solo hacia abajo y solo por encima del centro del sesgo: ahí están
        # los errores "corcheas leídas como negras". Por debajo, patrones con
        # síncopa tienen periodicidad de blanca y la corrección empeora.
        self.octave_corrected = False
        if self.octave_contrast is not None and self.bpm_grid[i] > self.bias_bpm:
            L = self.lags[i]
            if 2 * L < n - 1:
                rL, r2L = np.interp([L, 2 * L], idx, r)
                half = self.bpm_grid[i] / 2
                if r2L > 0 and r2L > rL * (1 + self.octave_contrast) and half >= self.bpm_grid[0]:
                    near = np.abs(self.bpm_grid / half - 1) <= 0.04
                    cand = np.where(near, scores, -np.inf)
                    i = int(np.argmax(cand))
                    self.octave_corrected = True
        bpm = float(self.bpm_grid[i])
        if 0 < i < len(scores) - 1:  # interpolación parabólica
            a, b, c = scores[i - 1], scores[i], scores[i + 1]
            den = a - 2 * b + c
            if den < 0:
                off = 0.5 * (a - c) / den
                bpm += off * (self.bpm_grid[1] - self.bpm_grid[0])
        conf = float(np.clip(raw[i], 0.0, 1.0))
        self.last_scores = scores
        self.last = TempoEstimate(bpm=bpm, period=60.0 / bpm, confidence=conf)
        return self.last
