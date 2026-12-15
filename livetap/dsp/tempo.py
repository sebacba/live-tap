"""Estimación de tempo por autocorrelación de la ODF (el "supervisor")."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TempoEstimate:
    bpm: float
    period: float  # segundos por negra
    confidence: float  # 0..1 (periodicidad de la ODF al período elegido)
    # Cuánto mejor es la octava elegida que la mejor alternativa (x2 o /2),
    # en puntaje de octava relativo (0 = empate, 1 = sin rival).
    octave_margin: float = 0.0


class TempoEstimator:
    """Autocorrelación de los últimos ``window_s`` segundos de ODF.

    Dos pasos:

    1. *Familia de período*: cada candidato T se puntúa con un peine armónico
       (T, 2T, 4T) por un sesgo log-gaussiano centrado en ``bias_bpm``.
    2. *Octava* (T/2, T o 2T): se elige por la repetición del compás de 4/4.
       Un rasgueo con patrón (p. ej. negra-corchea-negra-corchea-negra) se
       parece a sí mismo un compás después (4T) aunque cada golpe de púa
       tenga la misma fuerza; contar cada golpe como beat (T/2) deja beats
       "vacíos" donde la ODF no se repite (autocorrelación negativa en T/2).
       Puntaje de octava =
           sesgo² · (w4·r(4T) + w2·r(2T) + w1·r(T) − w_vacío·max(0, piso − r(T)))
       con r evaluada en el pico más cercano (±``peak_tol``) para tolerar
       deriva de tempo humana. r(4T) premia el período cuyo compás se repite;
       el término "vacío" descarta beats sin ataques (contar cada golpe como
       negra); el sesgo al cuadrado desempata patrones simétricos (que se
       repiten cada medio compás) a favor del tempo típico. Pesos ajustados
       con tools/eval_real.py y los sintéticos (ver README).

    La ODF se suaviza (gaussiana de ``smooth_s``) antes de autocorrelar: el
    jitter humano de ±10-20 ms entre golpes destruye la periodicidad de la
    ODF cruda (picos de 1-2 tramas) en lags largos como 4T.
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
        octave_contrast: float | None = None,
        smooth_s: float = 0.02,
        bar_octave: bool = True,
        octave_weights: tuple[float, float, float, float] = (0.0, 8.0, 0.0, 1.0),  # (w1, w_vacío, w2, w4)
        beat_floor: float = 0.06,
        octave_bias_power: float = 2.0,
        peak_tol: float = 0.02,
        n_seeds: int = 6,
        other_family_margin: float = 0.15,
        silence_fill: bool = False,
    ):
        self.silence_fill = silence_fill
        self._since = 0  # tramas desde el último reset

        self.other_family_margin = other_family_margin
        self.n_seeds = n_seeds
        self.octave_contrast = octave_contrast
        self.octave_corrected = False
        self.frame_rate = frame_rate
        self.n = int(round(window_s * frame_rate))
        self._buf = np.zeros(self.n, dtype=np.float64)
        self._i = 0
        self._count = 0
        self.min_fill = int(round(min_fill_s * frame_rate))
        self.bias_bpm = bias_bpm
        self.bias_octaves = bias_octaves
        self.bpm_grid = np.arange(bpm_min, bpm_max + 1e-9, 0.25)
        self.lags = 60.0 * frame_rate / self.bpm_grid
        self.bias = self._bias(self.bpm_grid)
        self.comb_weights = np.asarray(comb_weights, dtype=float)
        self.bar_octave = bar_octave
        self.octave_weights = octave_weights
        self.peak_tol = peak_tol
        self.beat_floor = beat_floor
        self.octave_bias_power = octave_bias_power
        if smooth_s > 0:
            s = smooth_s * frame_rate
            k = np.arange(-int(np.ceil(3 * s)), int(np.ceil(3 * s)) + 1)
            g = np.exp(-0.5 * (k / s) ** 2)
            self._kernel = g / g.sum()
        else:
            self._kernel = None
        self.last: TempoEstimate | None = None
        self.last_scores: np.ndarray | None = None
        self.last_octave_scores: dict[float, float] = {}
        self.last_r: np.ndarray | None = None

    def _bias(self, bpm):
        return np.exp(-0.5 * (np.log2(np.asarray(bpm) / self.bias_bpm) / self.bias_octaves) ** 2)

    def push(self, value: float) -> None:
        self._buf[self._i] = value
        self._i = (self._i + 1) % self.n
        self._count += 1
        self._since += 1

    def reset(self, keep_s: float = 0.0) -> None:
        """Olvida la historia (tramo nuevo). Conserva los últimos ``keep_s`` s.

        Con ``silence_fill`` la ventana queda llena de silencio (ceros) en vez
        de vacía: la autocorrelación usa la ventana entera desde el principio
        (como al arrancar tras la calibración) y basta ``min_fill_s`` de
        música nueva para estimar."""
        keep = self.history()[-int(round(keep_s * self.frame_rate)):] if keep_s > 0 else np.zeros(0)
        self._buf[:] = 0.0
        self._i = 0
        self._count = self.n if self.silence_fill else 0
        for v in keep:
            self.push(float(v))
        self._since = len(keep)
        self.last = None
        self.last_r = None

    @property
    def filled_s(self) -> float:
        return min(self._count, self.n) / self.frame_rate

    def history(self) -> np.ndarray:
        n = min(self._count, self.n)
        if self._count < self.n:
            return self._buf[:n].copy()
        return np.concatenate((self._buf[self._i :], self._buf[: self._i]))

    def _autocorr(self, x: np.ndarray) -> np.ndarray | None:
        n = len(x)
        if self._kernel is not None:
            x = np.convolve(x, self._kernel, mode="same")
        x = x - x.mean()
        nfft = 1 << int(np.ceil(np.log2(2 * n)))
        X = np.fft.rfft(x, nfft)
        r = np.fft.irfft(X * np.conj(X), nfft)[:n]
        if r[0] <= 1e-12:
            return None
        # Autocorrelación insesgada (compensa que hay menos solapamiento en lags largos).
        overlap = np.maximum(n - np.arange(n), 0.25 * n)
        return (r / overlap) / (r[0] / n)

    def _r_peak(self, r: np.ndarray, lag: float) -> float | None:
        """Máximo de r en lag·(1±peak_tol); None si no entra en la ventana."""
        hi = lag * (1 + self.peak_tol)
        if hi >= len(r) - 1:
            return None
        lo = lag * (1 - self.peak_tol)
        i0, i1 = int(np.floor(lo)), int(np.ceil(hi))
        cand = np.interp(np.linspace(lo, hi, 7), np.arange(len(r)), r)
        return float(max(cand.max(), r[i0 : i1 + 1].max()))

    def octave_score(self, r: np.ndarray, bpm: float) -> float | None:
        L = 60.0 * self.frame_rate / bpm
        w1, wv, w2, w4 = self.octave_weights
        r1 = self._r_peak(r, L)
        r2 = self._r_peak(r, 2 * L)
        if r1 is None or r2 is None:
            return None
        r4 = self._r_peak(r, 4 * L)
        if r4 is None:  # el compás no entra en la ventana: usar medio compás
            r4 = r2
        empty = max(0.0, self.beat_floor - self._presence(r, L, r1))
        return float(self._bias(bpm) ** self.octave_bias_power * (w4 * r4 + w2 * r2 + w1 * r1 - wv * empty))

    def _presence(self, r: np.ndarray, L: float, r1: float) -> float:
        """Presencia de ataques en el beat: pico local de r en T respecto de
        0,75·T y 1,25·T. Golpes débiles alternados con fuertes dan un pico
        chico pero positivo; un "beat" donde nunca hay ataque, ninguno."""
        idx = np.arange(len(r))
        return r1 - 0.5 * float(np.interp(0.75 * L, idx, r) + np.interp(1.25 * L, idx, r))

    def beat_presence_at(self, bpm: float) -> float | None:
        if self.last_r is None:
            return None
        L = 60.0 * self.frame_rate / bpm
        r1 = self._r_peak(self.last_r, L)
        return None if r1 is None else self._presence(self.last_r, L, r1)

    def octave_score_at(self, bpm: float) -> float | None:
        """Puntaje de octava de ``bpm`` con la autocorrelación de la última estimación."""
        if self.last_r is None or not (self.bpm_grid[0] * 0.97 <= bpm <= self.bpm_grid[-1] * 1.03):
            return None
        return self.octave_score(self.last_r, bpm)

    def estimate(self) -> TempoEstimate | None:
        x = self.history()
        n = len(x)
        if n < self.min_fill or self._since < self.min_fill or not np.any(x):
            return None
        r = self._autocorr(x)
        if r is None:
            return None
        self.last_r = r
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
        i_comb = i
        self.octave_corrected = False
        margin = 0.0
        self.last_octave_scores = {}
        if self.bar_octave:
            i, margin = self._choose_octave(r, scores, i)
        elif self.octave_contrast is not None and self.bpm_grid[i] > self.bias_bpm:
            # Heurística anterior: patrón fuerte-débil -> el pulso es 2T.
            L = self.lags[i]
            if 2 * L < n - 1:
                rL, r2L = np.interp([L, 2 * L], idx, r)
                half = self.bpm_grid[i] / 2
                if r2L > 0 and r2L > rL * (1 + self.octave_contrast) and half >= self.bpm_grid[0]:
                    i = self._near(scores, half)
                    self.octave_corrected = True
        bpm = float(self.bpm_grid[i])
        if 0 < i < len(scores) - 1:  # interpolación parabólica
            a, b, c = scores[i - 1], scores[i], scores[i + 1]
            den = a - 2 * b + c
            if den < 0:
                off = 0.5 * (a - c) / den
                bpm += off * (self.bpm_grid[1] - self.bpm_grid[0])
        # confianza = cuán periódica es la ODF (pico del peine), aunque la
        # octava elegida sea otra
        conf = float(np.clip(max(raw[i], raw[i_comb]), 0.0, 1.0))
        self.last_scores = scores
        self.last = TempoEstimate(bpm=bpm, period=60.0 / bpm, confidence=conf, octave_margin=margin)
        return self.last

    def _near(self, scores: np.ndarray, bpm: float, tol: float = 0.04) -> int:
        near = np.abs(self.bpm_grid / bpm - 1) <= tol
        return int(np.argmax(np.where(near, scores, -np.inf)))

    def _choose_octave(self, r: np.ndarray, scores: np.ndarray, i0: int) -> tuple[int, float]:
        lo, hi = self.bpm_grid[0], self.bpm_grid[-1]
        # semillas: los mejores máximos locales del peine (además de i0 puede
        # ganar, p. ej., la negra con puntillo de un patrón 3+3+2)
        peaks = np.nonzero((scores[1:-1] >= scores[:-2]) & (scores[1:-1] > scores[2:]))[0] + 1
        seeds = [i0] + [int(j) for j in peaks[np.argsort(scores[peaks])[::-1]][: self.n_seeds] if j != i0]
        cands: list[tuple[float, int, bool]] = []  # (puntaje, índice, ¿familia de i0?)
        seen: set[int] = set()
        for i_seed in seeds:
            for m in (0.5, 1.0, 2.0):
                b = self.bpm_grid[i_seed] * m
                if not (lo * 0.98 <= b <= hi * 1.02):
                    continue
                j = i_seed if m == 1.0 else self._near(scores, b)
                if any(abs(self.bpm_grid[j] / self.bpm_grid[k] - 1) < 0.02 for k in seen):
                    continue
                seen.add(j)
                s = self.octave_score(r, float(self.bpm_grid[j]))
                if s is not None:
                    cands.append((s, j, i_seed == i0))
                    self.last_octave_scores[float(self.bpm_grid[j])] = s
        if not cands:
            return i0, 0.0
        cands.sort(key=lambda c: c[0], reverse=True)
        fam = [c for c in cands if c[2]]
        if fam and not cands[0][2]:
            # Otra familia (p. ej. 2/3 del pico del peine) gana solo si es
            # claramente mejor: en corcheas parejas la negra con puntillo
            # empata casi con la negra y el sesgo la favorecería por error.
            f = fam[0][0]
            if cands[0][0] < f + max(self.other_family_margin, 0.5 * abs(f)):
                cands.remove(fam[0])
                cands.insert(0, fam[0])
        best_s, best_j = cands[0][0], cands[0][1]
        if len(cands) == 1 or best_s <= 0:
            margin = 1.0 if len(cands) == 1 and best_s > 0 else 0.0
        else:
            margin = float(np.clip((best_s - max(cands[1][0], 0.0)) / best_s, 0.0, 1.0))
        self.octave_corrected = best_j != i0
        return best_j, margin
