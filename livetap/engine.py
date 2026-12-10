"""Pipeline DSP (``Processor``) y el hilo que lo ejecuta en vivo (``Engine``).

Reloj maestro: índice absoluto de muestra de la fuente. Todos los tiempos
(onsets, beats, snapshot) están en segundos de ese reloj.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .audio.base import AudioSource
from .dsp.odf import HighPass, NoiseGate, SpectralFluxODF, dbfs
from .dsp.peaks import Onset, OnsetPicker
from .dsp.tempo import TempoEstimate, TempoEstimator
from .dsp.tracker import Beat, BeatTracker, TrackerParams, TrackerState


@dataclass
class EngineConfig:
    n_fft: int = 1024
    hop: int = 256
    # Compresión log1p(γ·|X|). Con γ=1 y audio <= 0 dBFS el flujo es casi
    # lineal: conserva los acentos (clave para elegir la octava y la fase) y
    # sigue siendo independiente del nivel, porque el picking y la
    # autocorrelación son relativos. γ grande (1000) aplana los acentos.
    gamma: float = 1.0
    two_band: bool = False
    highpass_hz: float = 70.0
    calibrate_s: float = 0.0  # >0: medir piso de ruido al inicio (no tocar)
    gate_margin_db: float = 10.0
    gate_floor_dbfs: float = -70.0
    onset_delta: float = 0.12
    min_onset_gap_s: float = 0.06
    # Corrección de la marca de tiempo de cada trama ODF respecto del centro
    # de la ventana (medida con los WAV sintéticos, ver tools/evaluate.py).
    onset_time_offset_s: float = -0.015
    bpm_min: float = 50.0
    bpm_max: float = 220.0
    bias_bpm: float = 120.0
    octave_contrast: float | None = 0.15
    tempo_window_s: float = 6.0
    tempo_every_s: float = 0.25
    tracker: TrackerParams = field(default_factory=TrackerParams)
    debug_history_s: float = 5.0


@dataclass(frozen=True)
class Snapshot:
    """Estado inmutable que el hilo DSP publica para la UI."""

    t_engine: float  # tiempo de la última trama procesada
    state: str  # CALIBRATING / ACQUIRING / LOCKED / HOLD
    period: float | None
    next_beat: float | None
    next_count: int
    downbeat_offset: int
    bpm: float | None  # del tracker (o del estimador si aún no enganchó)
    tempo_confidence: float
    dim: bool  # muchos beats sin ataques: la UI atenúa
    level_dbfs: float
    gate_dbfs: float
    dsp_load: float  # fracción de un núcleo usada por el DSP (0..1)
    overflows: int
    # depuración (referencias a tuplas/arrays que no se modifican después)
    odf_times: np.ndarray | None = None
    odf_values: np.ndarray | None = None
    onsets: tuple[float, ...] = ()
    beats: tuple[tuple[float, int], ...] = ()  # (t, número)

    def number_at(self, t: float) -> tuple[int, float] | None:
        """(número 1..4, segundos desde ese beat) proyectado al tiempo ``t``."""
        if self.period is None or self.next_beat is None:
            return None
        k = math.floor((t - self.next_beat) / self.period)
        count = self.next_count + k
        since = (t - self.next_beat) - k * self.period
        return (count - self.downbeat_offset) % 4 + 1, since


class Processor:
    """Pipeline puro en streaming: bloques de ``hop`` muestras -> eventos."""

    def __init__(self, samplerate: int, cfg: EngineConfig | None = None):
        self.cfg = cfg = cfg or EngineConfig()
        self.samplerate = samplerate
        self.hp = HighPass(samplerate, cfg.highpass_hz)
        self.gate = NoiseGate(cfg.gate_floor_dbfs, cfg.gate_margin_db)
        self.odf = SpectralFluxODF(samplerate, cfg.n_fft, cfg.hop, cfg.gamma, cfg.two_band)
        fr = self.odf.frame_rate
        self.frame_rate = fr
        self.picker = OnsetPicker(fr, delta=cfg.onset_delta, min_gap_s=cfg.min_onset_gap_s)
        self.tempo = TempoEstimator(
            fr, cfg.tempo_window_s, cfg.bpm_min, cfg.bpm_max, cfg.bias_bpm,
            octave_contrast=cfg.octave_contrast,
        )
        tp = cfg.tracker
        tp.bpm_min, tp.bpm_max = cfg.bpm_min, cfg.bpm_max
        self.tracker = BeatTracker(fr, tp)
        self._tempo_every = max(1, int(round(cfg.tempo_every_s * fr)))
        self._frames = 0
        self.pos = 0  # índice de la primera muestra del próximo bloque
        self._calib_end = int(cfg.calibrate_s * samplerate)
        if self._calib_end > 0:
            self.gate.begin_calibration()
        self.level_dbfs = -120.0
        self.tempo_estimate: TempoEstimate | None = None
        self._pending_resync: float | None = None
        # historia para depuración
        n_dbg = int(cfg.debug_history_s * fr)
        self.dbg_times: deque[float] = deque(maxlen=n_dbg)
        self.dbg_odf: deque[float] = deque(maxlen=n_dbg)
        self.dbg_onsets: deque[float] = deque(maxlen=64)
        self.dbg_beats: deque[tuple[float, int]] = deque(maxlen=32)

    @property
    def calibrating(self) -> bool:
        return self.gate.calibrating

    def frame_time(self, end_index: int) -> float:
        """Tiempo asignado a la trama que termina en ``end_index`` (exclusivo)."""
        return (end_index - self.cfg.n_fft / 2) / self.samplerate + self.cfg.onset_time_offset_s

    def request_resync(self, t: float) -> None:
        self._pending_resync = t

    def process_hop(self, x: np.ndarray, start_index: int | None = None) -> tuple[Onset | None, list[Beat]]:
        if start_index is not None:
            self.pos = start_index
        y = self.hp.process(x)
        self.odf.push(y)
        self.pos += len(x)
        t = self.frame_time(self.pos)
        rms = self.odf.frame_rms()
        self.level_dbfs = dbfs(rms)

        if self.gate.calibrating:
            self.gate.feed_calibration(rms)
            if self.pos >= self._calib_end:
                self.gate.end_calibration()
            gated = True
        else:
            gated = not self.gate.is_open(rms)
        value, _low = self.odf.compute(gated)
        self.tempo.push(value)
        self.dbg_times.append(t)
        self.dbg_odf.append(value)
        self._frames += 1

        onset = self.picker.process(value, t)
        onsets: list[Onset] = []
        if onset is not None:
            onsets.append(onset)
            self.dbg_onsets.append(onset.t)

        if self._frames % self._tempo_every == 0:
            self.tempo_estimate = self.tempo.estimate()

        beats: list[Beat] = []
        if not self.gate.calibrating:
            beats = self.tracker.update(t, onsets, self.tempo_estimate, self.tempo.history())
            for b in beats:
                self.dbg_beats.append((b.t, b.number))
        if self._pending_resync is not None:
            self.tracker.resync(self._pending_resync)
            self._pending_resync = None
        return onset, beats

    def state_name(self) -> str:
        if self.gate.calibrating:
            return "CALIBRATING"
        return self.tracker.state.value

    def snapshot(self, dsp_load: float = 0.0, overflows: int = 0, debug: bool = True) -> Snapshot:
        tr = self.tracker
        te = self.tempo_estimate
        locked = tr.state != TrackerState.ACQUIRING and tr.period is not None
        bpm = 60.0 / tr.period if locked else (te.bpm if te else None)
        t = self.frame_time(self.pos)
        return Snapshot(
            t_engine=t,
            state=self.state_name(),
            period=tr.period if locked else None,
            next_beat=tr.next_beat if locked else None,
            next_count=tr.next_count,
            downbeat_offset=tr.downbeat_offset,
            bpm=bpm,
            tempo_confidence=te.confidence if te else 0.0,
            dim=locked and tr.silence_beats(t) >= tr.p.dim_after_beats,
            level_dbfs=self.level_dbfs,
            gate_dbfs=self.gate.threshold_dbfs,
            dsp_load=dsp_load,
            overflows=overflows,
            odf_times=np.fromiter(self.dbg_times, float) if debug else None,
            odf_values=np.fromiter(self.dbg_odf, float) if debug else None,
            onsets=tuple(self.dbg_onsets) if debug else (),
            beats=tuple(self.dbg_beats) if debug else (),
        )


# ---------------------------------------------------------------------------
@dataclass
class OfflineResult:
    beats: list[Beat]
    onsets: list[Onset]
    tempo_trace: list[tuple[float, float, float]]  # (t, bpm, confianza)
    state_trace: list[tuple[float, str]]  # cambios de estado
    first_lock_t: float | None
    duration_s: float
    cpu_s: float  # tiempo de CPU del hilo

    @property
    def beat_times(self) -> np.ndarray:
        return np.array([b.t for b in self.beats])

    @property
    def realtime_factor(self) -> float:
        """Fracción de un núcleo que haría falta en tiempo real."""
        return self.cpu_s / self.duration_s if self.duration_s else 0.0


def run_offline(samples: np.ndarray, samplerate: int, cfg: EngineConfig | None = None) -> OfflineResult:
    """Procesa un array completo, bloque a bloque, igual que en vivo."""
    proc = Processor(samplerate, cfg)
    hop = proc.cfg.hop
    beats: list[Beat] = []
    onsets: list[Onset] = []
    tempo_trace: list[tuple[float, float, float]] = []
    state_trace: list[tuple[float, str]] = []
    last_state = None
    last_te = None
    n = len(samples) - len(samples) % hop
    c0 = time.thread_time()
    for start in range(0, n, hop):
        o, bs = proc.process_hop(samples[start : start + hop])
        if o is not None:
            onsets.append(o)
        beats.extend(bs)
        st = proc.state_name()
        t = proc.frame_time(proc.pos)
        if st != last_state:
            state_trace.append((t, st))
            last_state = st
        te = proc.tempo_estimate
        if te is not None and te is not last_te:
            tempo_trace.append((t, te.bpm, te.confidence))
            last_te = te
    cpu = time.thread_time() - c0
    return OfflineResult(beats, onsets, tempo_trace, state_trace, proc.tracker.first_lock_t, n / samplerate, cpu)


# ---------------------------------------------------------------------------
class Engine(threading.Thread):
    """Hilo DSP: lee de la fuente, procesa y publica ``snapshot``."""

    def __init__(self, source: AudioSource, cfg: EngineConfig | None = None, recorder=None):
        super().__init__(name="livetap-dsp", daemon=True)
        self.source = source
        self.cfg = cfg or EngineConfig()
        self.recorder = recorder
        self.processor = Processor(source.samplerate, self.cfg)
        self.snapshot: Snapshot = self.processor.snapshot(debug=False)
        self._stop_evt = threading.Event()
        self.error: BaseException | None = None
        self.dsp_load = 0.0
        self.cpu_s = 0.0  # CPU total del hilo DSP (thread_time)
        self.audio_s = 0.0  # audio procesado
        self.finished = False

    def request_resync(self, t: float) -> None:
        self.processor.request_resync(t)

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        hop = self.cfg.hop
        audio_s_per_hop = hop / self.source.samplerate
        load_ema = 0.0
        n = 0
        cpu0 = time.thread_time()
        try:
            self.source.start()
            while not self._stop_evt.is_set():
                r = self.source.read(hop, timeout=0.5)
                if r is None:
                    if self.source.finished:
                        break
                    continue
                idx, x = r
                # perf_counter: thread_time en Windows tiene resolución de ~15 ms
                c0 = time.perf_counter()
                if self.recorder is not None:
                    self.recorder.write(x)
                self.processor.process_hop(x, idx)
                n += 1
                debug = n % 3 == 0
                load_ema = 0.98 * load_ema + 0.02 * ((time.perf_counter() - c0) / audio_s_per_hop)
                self.dsp_load = load_ema
                self.audio_s += audio_s_per_hop
                self.cpu_s = time.thread_time() - cpu0
                if debug:
                    self.snapshot = self.processor.snapshot(load_ema, self.source.overflows, debug=True)
                else:
                    prev = self.snapshot
                    s = self.processor.snapshot(load_ema, self.source.overflows, debug=False)
                    # conservar los datos de depuración anteriores
                    self.snapshot = replace(
                        s, odf_times=prev.odf_times, odf_values=prev.odf_values,
                        onsets=prev.onsets, beats=prev.beats,
                    )
        except BaseException as exc:  # noqa: BLE001 - se informa en la UI
            self.error = exc
        finally:
            self.finished = True
            try:
                self.source.stop()
            finally:
                if self.recorder is not None:
                    self.recorder.close()
