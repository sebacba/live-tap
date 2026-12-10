"""Captura en vivo (ASIO u otro host API) con un callback mínimo."""
from __future__ import annotations

import time

import numpy as np

from .base import AudioSource
from .devices import hostapi_name, resolve_input_device, sd
from .ringbuffer import RingBuffer


class AsioInput(AudioSource):
    is_live = True

    def __init__(
        self,
        device: str | int | None = None,
        channel: int = 1,
        samplerate: int = 48000,
        blocksize: int = 256,
    ):
        self.device_index = resolve_input_device(device)
        info = sd.query_devices(self.device_index)
        self.device_name = info["name"]
        self.hostapi = hostapi_name(self.device_index)
        if not 1 <= channel <= info["max_input_channels"]:
            raise ValueError(
                f"Canal {channel} inválido: '{self.device_name}' tiene "
                f"{info['max_input_channels']} entradas."
            )
        self.channel = channel
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)

        if self.hostapi == "ASIO":
            # ASIO permite abrir solo el canal elegido.
            extra = sd.AsioSettings(channel_selectors=[channel - 1])
            n_ch, self._col = 1, 0
        else:
            extra = None
            n_ch, self._col = channel, channel - 1

        self._rb = RingBuffer(self.samplerate * 4)
        self._last: tuple[int, float] | None = None  # (muestras escritas, perf_counter)
        self.callback_status_count = 0
        self._stream = sd.InputStream(
            device=self.device_index,
            channels=n_ch,
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype="float32",
            latency="low",
            extra_settings=extra,
            callback=self._callback,
        )

    # Hilo de audio: copiar y salir. Nada de asignaciones grandes ni locks largos.
    def _callback(self, indata, frames, time_info, status):  # noqa: ARG002
        if status:
            self.callback_status_count += 1
        self._rb.write(indata[:, self._col])
        self._last = (self._rb.written, time.perf_counter())

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        finally:
            self._rb.close()

    def read(self, n: int, timeout: float = 0.5) -> tuple[int, np.ndarray] | None:
        return self._rb.read(n, timeout)

    def now_samples(self) -> float:
        last = self._last
        if last is None:
            return 0.0
        written, t = last
        # La última muestra entregada entró al A/D ~latencia antes del callback.
        return written + (time.perf_counter() - t + self.input_latency_s) * self.samplerate

    @property
    def input_latency_s(self) -> float:
        lat = self._stream.latency
        return float(lat[0] if isinstance(lat, (tuple, list)) else lat)

    @property
    def overflows(self) -> int:
        return self._rb.overflows + self.callback_status_count

    @property
    def description(self) -> str:
        return (
            f"{self.device_name} [{self.hostapi}] canal {self.channel} · "
            f"{self.samplerate} Hz · buffer {self.blocksize} · "
            f"lat. entrada {self.input_latency_s * 1000:.1f} ms"
        )
