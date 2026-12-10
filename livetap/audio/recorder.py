"""Grabación de la sesión en vivo a WAV (lo escribe el hilo DSP, no el de audio)."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import soundfile as sf


def default_recording_path(folder: str | Path = "recordings") -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(folder) / f"sesion-{stamp}.wav"


class WavRecorder:
    def __init__(self, path: str | Path, samplerate: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = sf.SoundFile(str(self.path), mode="w", samplerate=samplerate, channels=1, subtype="PCM_24")

    def write(self, block: np.ndarray) -> None:
        self._f.write(block)

    def close(self) -> None:
        self._f.close()
