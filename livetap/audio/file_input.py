"""Fuente desde archivo WAV con la misma interfaz que la captura en vivo."""
from __future__ import annotations

import time

import numpy as np
import soundfile as sf

from .base import AudioSource


class FileInput(AudioSource):
    """Lee un archivo de audio (mezcla a mono).

    realtime=True: entrega bloques al ritmo del reloj (para la UI).
    realtime=False: lo más rápido posible (evaluación offline).
    play=True: además lo reproduce por la salida por defecto del sistema.
    """

    def __init__(self, path: str, realtime: bool = True, play: bool = False, channel: int | None = None):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if channel is not None:
            mono = data[:, channel - 1]
        else:
            mono = data.mean(axis=1)
        self.path = str(path)
        self.samples = np.ascontiguousarray(mono, dtype=np.float32)
        self.samplerate = int(sr)
        self.realtime = realtime
        self.play = play and realtime
        self._pos = 0
        self._t0: float | None = None
        self._out_latency = 0.0
        self._finished = False

    def start(self) -> None:
        if self.play:
            from .devices import sd

            sd.play(self.samples, self.samplerate)
            try:
                lat = sd.get_stream().latency
                self._out_latency = float(lat[1] if isinstance(lat, (tuple, list)) else lat)
            except Exception:  # pragma: no cover - depende del dispositivo
                self._out_latency = 0.0
        self._t0 = time.perf_counter()

    def stop(self) -> None:
        if self.play:
            from .devices import sd

            sd.stop()
        self._finished = True

    def now_samples(self) -> float:
        if not self.realtime:
            return float(self._pos)
        if self._t0 is None:
            return 0.0
        return (time.perf_counter() - self._t0 - self._out_latency) * self.samplerate

    def read(self, n: int, timeout: float = 0.5) -> tuple[int, np.ndarray] | None:
        if self._pos >= len(self.samples) or self._finished:
            self._finished = True
            return None
        if self.realtime:
            deadline = time.perf_counter() + timeout
            while self.now_samples() < self._pos + n:
                if time.perf_counter() > deadline:
                    return None
                time.sleep(0.001)
        start = self._pos
        chunk = self.samples[start : start + n]
        if len(chunk) < n:
            chunk = np.concatenate((chunk, np.zeros(n - len(chunk), dtype=np.float32)))
        self._pos += n
        return start, chunk

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def description(self) -> str:
        dur = len(self.samples) / self.samplerate
        modo = "tiempo real" if self.realtime else "rápido"
        return f"Archivo {self.path} · {self.samplerate} Hz · {dur:.1f} s · {modo}"
