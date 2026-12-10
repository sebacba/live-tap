"""Interfaz común de las fuentes de audio (ASIO en vivo o archivo WAV)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AudioSource(ABC):
    """Fuente mono float32.

    Reloj: todo el sistema mide el tiempo en *muestras de la fuente*
    (índice absoluto / samplerate). ``now_samples`` dice qué muestra está
    entrando al conversor A/D *ahora mismo*, para que la UI pueda proyectar
    los beats predichos al instante real.
    """

    samplerate: int
    is_live: bool = False

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def read(self, n: int, timeout: float = 0.5) -> tuple[int, np.ndarray] | None:
        """(índice_absoluto, n muestras) o None (timeout o fin)."""

    @abstractmethod
    def now_samples(self) -> float: ...

    @property
    def finished(self) -> bool:
        return False

    @property
    def input_latency_s(self) -> float:
        return 0.0

    @property
    def overflows(self) -> int:
        return 0

    @property
    def description(self) -> str:
        return self.__class__.__name__
