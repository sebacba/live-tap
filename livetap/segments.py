"""Tramos de ejecución: desde el primer ataque hasta que el guitarrista para.

Sirve para las pruebas: un cronómetro del tramo en curso y una lista con la
duración y el BPM promedio de cada tramo terminado.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: float  # primer ataque (s, reloj de audio)
    end: float  # último ataque
    bpm: float | None  # mediana del BPM del tracker mientras estuvo enganchado
    locked_frac: float  # fracción del tramo con el tracker enganchado

    @property
    def duration(self) -> float:
        return self.end - self.start


class SegmentLog:
    """Agrupa ataques en tramos separados por silencios.

    Un tramo empieza con el primer ataque y termina cuando pasan
    ``end_silence_s`` segundos sin ataques. Los tramos con menos de
    ``min_onsets`` ataques o más cortos que ``min_duration_s`` se descartan
    (golpes sueltos, ruido al apoyar la mano).
    """

    def __init__(self, end_silence_s: float = 1.5, min_onsets: int = 6, min_duration_s: float = 3.0):
        self.end_silence_s = end_silence_s
        self.min_onsets = min_onsets
        self.min_duration_s = min_duration_s
        self.segments: list[Segment] = []
        self._start: float | None = None
        self._last_onset: float | None = None
        self._n_onsets = 0
        self._bpms: list[float] = []
        self._frames = 0

    @property
    def active(self) -> bool:
        return self._start is not None

    @property
    def start(self) -> float | None:
        """Primer ataque del tramo en curso (None si no se está tocando)."""
        return self._start

    def elapsed(self, t: float) -> float:
        return max(0.0, t - self._start) if self._start is not None else 0.0

    def update(self, t: float, onset_t: float | None, locked_bpm: float | None) -> Segment | None:
        """Llamar una vez por trama. Devuelve el tramo si acaba de terminar."""
        finished = None
        if self._start is not None and onset_t is None and t - self._last_onset > self.end_silence_s:
            finished = self._close()
        if onset_t is not None:
            if self._start is None:
                self._start = onset_t
                self._n_onsets = 0
                self._bpms = []
                self._frames = 0
            self._last_onset = onset_t
            self._n_onsets += 1
        if self._start is not None:
            self._frames += 1
            if locked_bpm is not None:
                self._bpms.append(locked_bpm)
        return finished

    def flush(self) -> Segment | None:
        """Cierra el tramo en curso (al salir de la aplicación)."""
        return self._close() if self._start is not None else None

    def _close(self) -> Segment | None:
        seg = None
        dur = self._last_onset - self._start
        if self._n_onsets >= self.min_onsets and dur >= self.min_duration_s:
            bpm = float(np.median(self._bpms)) if self._bpms else None
            frac = len(self._bpms) / self._frames if self._frames else 0.0
            seg = Segment(self._start, self._last_onset, bpm, frac)
            self.segments.append(seg)
        self._start = None
        self._last_onset = None
        return seg
