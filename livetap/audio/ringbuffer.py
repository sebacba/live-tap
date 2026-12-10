"""Ring buffer de un productor / un consumidor para audio float32.

El callback de audio llama a ``write`` (copia y sale). El hilo DSP llama a
``read`` y recibe, además de las muestras, el índice absoluto de la primera
muestra leída: ese índice es el reloj maestro del sistema.
"""
from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity debe ser > 0")
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._w = 0  # total de muestras escritas
        self._r = 0  # total de muestras leídas (o descartadas)
        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self.overflows = 0  # veces que el lector no dio abasto y se perdió audio

    @property
    def written(self) -> int:
        return self._w

    @property
    def available(self) -> int:
        return self._w - self._r

    def write(self, data: np.ndarray) -> None:
        n = len(data)
        if n == 0:
            return
        with self._cond:
            if n > self._cap:
                self._r += n - self._cap  # lo que no entra se pierde
                self._w += n - self._cap
                data = data[-self._cap:]
                n = self._cap
            free = self._cap - (self._w - self._r)
            if n > free:
                self._r += n - free  # descartar lo más viejo
                self.overflows += 1
            start = self._w % self._cap
            end = start + n
            if end <= self._cap:
                self._buf[start:end] = data
            else:
                k = self._cap - start
                self._buf[start:] = data[:k]
                self._buf[: end - self._cap] = data[k:]
            self._w += n
            self._cond.notify()

    def read(self, n: int, timeout: float | None = None) -> tuple[int, np.ndarray] | None:
        """Devuelve (índice_absoluto, muestras) con exactamente ``n`` muestras,
        o ``None`` si vence el timeout o el buffer se cerró sin datos suficientes."""
        with self._cond:
            ok = self._cond.wait_for(lambda: self._w - self._r >= n or self._closed, timeout)
            if not ok or self._w - self._r < n:
                return None
            start_idx = self._r
            start = self._r % self._cap
            end = start + n
            if end <= self._cap:
                out = self._buf[start:end].copy()
            else:
                k = self._cap - start
                out = np.concatenate((self._buf[start:], self._buf[: end - self._cap]))
            self._r += n
            return start_idx, out

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
