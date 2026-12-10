"""Seguimiento de fase del pulso (PLL) con estados ACQUIRING / LOCKED / HOLD."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .peaks import Onset
from .tempo import TempoEstimate


class TrackerState(str, Enum):
    ACQUIRING = "ACQUIRING"
    LOCKED = "LOCKED"
    HOLD = "HOLD"


@dataclass
class TrackerParams:
    window_frac: float = 0.2  # ventana de captura: ±0,2·T alrededor del beat predicho
    alpha: float = 0.3  # corrección de fase
    beta: float = 0.05  # corrección de período
    acquire_confidence: float = 0.2  # confianza mínima del tempo para enganchar
    acquire_window_s: float = 4.0  # ODF usada para la adquisición de fase
    retempo_tolerance: float = 0.08  # diferencia supervisor/tracker que dispara reenganche
    retempo_hold_s: float = 1.5  # ...si se sostiene este tiempo
    # Salto x2 o /2 del supervisor. Desactivado (inf): la octava del estimador
    # oscila y seguirla empeora 70 y 180 BPM en los sintéticos.
    octave_hold_s: float = math.inf
    # Exigir tempo estable antes de enganchar. 0 = enganchar enseguida: en los
    # sintéticos esperar 1-2 s empeora (el estimador deriva a la octava mala).
    acquire_stable_s: float = 0.0
    retempo_confidence: float = 0.3
    unmatched_reacquire: int = 8  # onsets fuertes seguidos fuera de ventana -> reenganche
    hold_after_beats: float = 2.0  # sin ataques -> HOLD (inercia)
    dim_after_beats: float = 8.0  # sin ataques -> la UI atenúa el contador
    lost_after_beats: float = 16.0  # sin ataques -> se pierde el enganche
    bpm_min: float = 50.0
    bpm_max: float = 220.0


@dataclass(frozen=True)
class Beat:
    t: float
    count: int  # índice absoluto de beat desde el primer enganche
    number: int  # 1..4


class BeatTracker:
    def __init__(self, frame_rate: float, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.frame_rate = frame_rate
        self.state = TrackerState.ACQUIRING
        self.period: float | None = None
        self.next_beat: float | None = None
        self.next_count = 0
        self.downbeat_offset = 0
        self.last_onset_t = -math.inf
        self.err_ema = 0.0
        self.strength_level = 0.0
        self.unmatched_streak = 0
        self._retempo_since: float | None = None
        self._retempo_kind: str | None = None
        self._stable_ref: tuple[float, float] | None = None
        self._fresh = True  # el próximo enganche empieza a contar desde 1
        self.lock_count = 0  # cantidad de (re)enganches
        self.first_lock_t: float | None = None

    # ---- utilidades -----------------------------------------------------
    def number_of(self, count: int) -> int:
        return (count - self.downbeat_offset) % 4 + 1

    def silence_beats(self, t_now: float) -> float:
        if self.period is None or not math.isfinite(self.last_onset_t):
            return math.inf
        return (t_now - self.last_onset_t) / self.period

    def _clamp_period(self, T: float) -> float:
        return float(np.clip(T, 60.0 / self.p.bpm_max, 60.0 / self.p.bpm_min))

    # ---- adquisición de fase -------------------------------------------
    def _acquire(self, t_now: float, period: float, odf: np.ndarray) -> None:
        """Elige la fase cuyo tren de pulsos (período ``period``) mejor
        coincide con la ODF reciente. ``odf`` termina en la trama de ``t_now``."""
        fr = self.frame_rate
        n = min(len(odf), int(self.p.acquire_window_s * fr))
        seg = odf[-n:]
        # leve suavizado para tolerar jitter humano de ±1 trama; al cuadrado
        # para que manden los ataques más fuertes (el acento del tiempo fuerte)
        # y no la cantidad de ataques (en una síncopa hay tantos a contratiempo).
        seg = np.convolve(seg, [0.25, 0.5, 0.25], mode="same") ** 2
        seg_t0 = t_now - (n - 1) / fr
        phases = np.arange(0.0, period, 1.0 / fr)
        k = np.arange(int(n / fr / period) + 1)
        # tiempos (fase x pulso) hacia atrás desde t_now
        times = t_now - phases[:, None] - k[None, :] * period
        pos = (times - seg_t0) * fr
        valid = pos >= 0
        vals = np.interp(np.clip(pos, 0, n - 1), np.arange(n), seg)
        # pesar más los pulsos recientes
        w = np.exp(-k / max(1.0, len(k) / 2))[None, :]
        score = (vals * valid * w).sum(axis=1)
        best = int(np.argmax(score))
        last_beat = t_now - phases[best]
        self.period = self._clamp_period(period)
        self.next_beat = last_beat + self.period
        while self.next_beat <= t_now:
            self.next_beat += self.period
        if self._fresh:
            self.next_count = 0
            self.downbeat_offset = 0
            self._fresh = False
        self.state = TrackerState.LOCKED
        self.err_ema = 0.0
        self.unmatched_streak = 0
        self._retempo_since = None
        self._retempo_kind = None
        self.lock_count += 1
        if self.first_lock_t is None:
            self.first_lock_t = t_now

    def reset(self) -> None:
        self.state = TrackerState.ACQUIRING
        self.period = None
        self.next_beat = None
        self._fresh = True

    # ---- PLL --------------------------------------------------------------
    def _on_onset(self, o: Onset) -> None:
        self.last_onset_t = o.t
        self.strength_level = max(o.strength, self.strength_level * 0.97)
        T = self.period
        prev_b = self.next_beat - T
        tb = prev_b if abs(o.t - prev_b) <= abs(o.t - self.next_beat) else self.next_beat
        e = o.t - tb
        if abs(e) <= self.p.window_frac * T:
            w = min(1.0, o.strength / (0.5 * self.strength_level + 1e-9))
            self.next_beat += self.p.alpha * w * e
            self.period = self._clamp_period(T + self.p.beta * w * e)
            self.err_ema = 0.8 * self.err_ema + 0.2 * abs(e) / T
            self.unmatched_streak = 0
            if self.state == TrackerState.HOLD:
                self.state = TrackerState.LOCKED
        elif o.strength >= 0.5 * self.strength_level:
            # onset fuerte lejos de cualquier beat (no corchea: esas caen en 0,5·T)
            near_half = abs(abs(e) - 0.5 * T) <= self.p.window_frac * T
            if not near_half:
                self.unmatched_streak += 1

    def update(
        self,
        t_now: float,
        onsets: list[Onset],
        tempo: TempoEstimate | None,
        odf_history: np.ndarray,
    ) -> list[Beat]:
        """Avanza el tracker hasta ``t_now``. Devuelve los beats emitidos."""
        if self.state == TrackerState.ACQUIRING:
            for o in onsets:
                self.last_onset_t = o.t
                self.strength_level = max(o.strength, self.strength_level * 0.97)
            recent = (t_now - self.last_onset_t) < 1.5
            if tempo is not None and tempo.confidence >= self.p.acquire_confidence and recent:
                # estabilidad: mismo tempo (±4 %) durante acquire_stable_s
                if self._stable_ref is None or abs(tempo.period / self._stable_ref[0] - 1) > 0.04:
                    self._stable_ref = (tempo.period, t_now)
                if t_now - self._stable_ref[1] >= self.p.acquire_stable_s:
                    self._acquire(t_now, tempo.period, odf_history)
                    self._stable_ref = None
                else:
                    return []
            else:
                self._stable_ref = None
                return []
        else:
            for o in onsets:
                self._on_onset(o)

        # supervisor: ¿el tempo cambió de verdad? Un cambio normal se acepta
        # tras retempo_hold_s; un salto de octava (x2 o /2) exige más tiempo
        # sostenido, para no oscilar entre negra y corchea.
        if tempo is not None and tempo.confidence >= self.p.retempo_confidence:
            ratio = tempo.period / self.period
            tol = self.p.retempo_tolerance
            if abs(ratio - 1.0) <= tol:
                kind = None
            elif any(abs(ratio - m) <= tol * m for m in (0.5, 2.0)):
                kind = "octave"
            else:
                kind = "tempo"
            if kind is None:
                self._retempo_since = None
                self._retempo_kind = None
            else:
                if self._retempo_since is None or kind != self._retempo_kind:
                    self._retempo_since = t_now
                    self._retempo_kind = kind
                hold = self.p.octave_hold_s if kind == "octave" else self.p.retempo_hold_s
                if t_now - self._retempo_since >= hold:
                    self._acquire(t_now, tempo.period, odf_history)
        if self.unmatched_streak >= self.p.unmatched_reacquire and tempo is not None:
            self._acquire(t_now, tempo.period, odf_history)

        # silencios
        sb = self.silence_beats(t_now)
        if self.state == TrackerState.LOCKED and sb >= self.p.hold_after_beats:
            self.state = TrackerState.HOLD
        if self.state == TrackerState.HOLD and sb >= self.p.lost_after_beats:
            self.reset()
            return []

        emitted: list[Beat] = []
        while self.next_beat <= t_now:
            emitted.append(Beat(self.next_beat, self.next_count, self.number_of(self.next_count)))
            self.next_beat += self.period
            self.next_count += 1
        return emitted

    def resync(self, t: float) -> None:
        """Hace que el beat más cercano a ``t`` sea el "1"."""
        if self.period is None or self.next_beat is None:
            return
        k = round((t - self.next_beat) / self.period)
        self.downbeat_offset = self.next_count + k
