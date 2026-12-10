"""Preproceso, compuerta de ruido y función de detección de onsets (ODF).

Todo es *streaming*: se alimenta un bloque de ``hop`` muestras por llamada.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class HighPass:
    """Pasa-altos Butterworth de 2º orden con estado (quita DC y rumble)."""

    def __init__(self, samplerate: int, cutoff_hz: float = 70.0):
        self.sos = butter(2, cutoff_hz, btype="highpass", fs=samplerate, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32, copy=False)


def dbfs(rms: float) -> float:
    return 20.0 * np.log10(max(rms, 1e-12))


class NoiseGate:
    """Compuerta por RMS de trama. Calibrable midiendo el piso de ruido.

    Durante la calibración se acumulan los RMS; al terminar el umbral queda en
    percentil 95 del ruido + ``margin_db`` (nunca por debajo de ``floor_dbfs``).
    """

    def __init__(self, floor_dbfs: float = -70.0, margin_db: float = 10.0):
        self.floor_dbfs = floor_dbfs
        self.margin_db = margin_db
        self.threshold_rms = 10 ** (floor_dbfs / 20)
        self._calib: list[float] | None = None
        self.noise_dbfs: float | None = None

    def begin_calibration(self) -> None:
        self._calib = []

    @property
    def calibrating(self) -> bool:
        return self._calib is not None

    def feed_calibration(self, rms: float) -> None:
        if self._calib is not None:
            self._calib.append(rms)

    def end_calibration(self) -> None:
        if self._calib:
            noise = float(np.percentile(self._calib, 95))
            self.noise_dbfs = dbfs(noise)
            thr_db = max(self.noise_dbfs + self.margin_db, self.floor_dbfs)
            self.threshold_rms = 10 ** (thr_db / 20)
        self._calib = None

    def is_open(self, rms: float) -> bool:
        return rms >= self.threshold_rms

    @property
    def threshold_dbfs(self) -> float:
        return dbfs(self.threshold_rms)


class SpectralFluxODF:
    """Flujo espectral con compresión logarítmica.

    ODF[n] = media sobre bins de max(0, log(1+γ|X_n|) - log(1+γ|X_{n-1}|)).
    Con ``two_band`` la ODF es el promedio de la banda grave (< split_hz) y la
    aguda, para que el palm mute pese tanto como los acordes abiertos.
    Además devuelve siempre el flujo de la banda grave (útil para acentos).
    """

    def __init__(
        self,
        samplerate: int,
        n_fft: int = 1024,
        hop: int = 256,
        gamma: float = 1.0,
        two_band: bool = False,
        split_hz: float = 250.0,
        min_hz: float = 40.0,
        max_hz: float = 8000.0,
    ):
        if hop > n_fft:
            raise ValueError("hop debe ser <= n_fft")
        self.samplerate = samplerate
        self.n_fft = n_fft
        self.hop = hop
        self.gamma = gamma
        self.two_band = two_band
        self.window = np.hanning(n_fft + 1)[:-1].astype(np.float32)  # Hann periódica
        self._norm = 2.0 / self.window.sum()  # |X| ~ amplitud de una senoidal
        self.frame = np.zeros(n_fft, dtype=np.float32)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)
        self.band_all = (freqs >= min_hz) & (freqs <= max_hz)
        self.band_low = (freqs >= min_hz) & (freqs < split_hz)
        self.band_high = (freqs >= split_hz) & (freqs <= max_hz)
        self._prev: np.ndarray | None = None

    @property
    def frame_rate(self) -> float:
        return self.samplerate / self.hop

    def push(self, hop_samples: np.ndarray) -> np.ndarray:
        """Desplaza la trama y agrega el bloque nuevo. Devuelve la trama actual."""
        h = len(hop_samples)
        self.frame[:-h] = self.frame[h:]
        self.frame[-h:] = hop_samples
        return self.frame

    def frame_rms(self) -> float:
        return float(np.sqrt(np.mean(self.frame * self.frame)))

    def compute(self, gated: bool = False) -> tuple[float, float]:
        """Calcula la ODF de la trama actual -> (odf, flujo_graves)."""
        mag = np.abs(np.fft.rfft(self.frame * self.window)) * self._norm
        prev = self._prev
        self._prev = mag
        if prev is None or gated:
            return 0.0, 0.0
        d = np.log1p(self.gamma * mag) - np.log1p(self.gamma * prev)
        np.maximum(d, 0.0, out=d)
        low = float(d[self.band_low].mean())
        if self.two_band:
            odf = 0.5 * (low + float(d[self.band_high].mean()))
        else:
            odf = float(d[self.band_all].mean())
        return odf, low

    def process(self, hop_samples: np.ndarray, gated: bool = False) -> tuple[float, float]:
        self.push(hop_samples)
        return self.compute(gated)
