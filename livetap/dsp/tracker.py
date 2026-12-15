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
    # ODF^p al elegir la fase. p=2 hacía mandar el acento, pero con golpes de
    # púa parejos (negra-corchea-negra-corchea-negra) dos ataques a
    # contratiempo le ganaban a tres en tiempo: p=1 cuenta los ataques.
    phase_power: float = 1.0
    retempo_tolerance: float = 0.08  # diferencia supervisor/tracker que dispara reenganche
    retempo_hold_s: float = 1.5  # ...si se sostiene este tiempo
    # Corrección de octava (x2 o /2) tras enganchar: en cada estimación el
    # Processor compara el puntaje de octava (repetición del compás, ver
    # dsp/tempo.py) del período actual con el de su doble y su mitad. Se salta
    # si, en promedio durante octave_window_s, la alternativa gana por
    # octave_threshold (relativo) y casi siempre es la misma. Después de un
    # salto (o de enganchar) se espera octave_cooldown_s: sin oscilar.
    octave_window_s: float = 2.0
    octave_threshold: float = 0.08
    octave_cooldown_s: float = 6.0
    # Bajar a la mitad de tempo solo si los beats actuales están "vacíos"
    # (presencia de ataques < este valor, ver TempoEstimator.beat_presence):
    # es el error de contar cada golpe de púa. Si cada beat tiene ataque, la
    # mitad solo ganaría por el sesgo o por un patrón de dos compases.
    octave_half_presence: float = 0.12
    # Si el supervisor (la estimación de tempo) también elige la alternativa
    # de forma sostenida, la evidencia es doble: se salta aunque los beats
    # tengan ataques y con un enfriamiento previo más corto.
    octave_agree_cooldown_s: float = 2.0
    # Exigir tempo estable (±4 %) antes de enganchar: con 0,5 s (3 estimaciones)
    # se descarta la primera estimación de un tramo, hecha con solo 2,5 s de
    # ODF. Más (1-2 s) retrasa el enganche sin mejorar la octava.
    acquire_stable_s: float = 0.5
    retempo_confidence: float = 0.3
    # No enganchar con ruido: hacen falta al menos acquire_min_onsets ataques
    # en los últimos acquire_onsets_s segundos.
    acquire_min_onsets: int = 4
    acquire_onsets_s: float = 2.0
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
        self._recent_onsets: list[float] = []
        self._octave_block_until = -math.inf
        self._octave_ev: list[tuple[float, float, float, bool]] = []  # (t, mult, ventaja, ¿supervisor de acuerdo?)
        self.lock_count = 0  # cantidad de (re)enganches
        self.retempo_events = 0  # reenganches por cambio de tempo (sin pausa)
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
        seg = np.convolve(seg, [0.25, 0.5, 0.25], mode="same") ** self.p.phase_power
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
        fresh = self._fresh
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
        self._octave_ev = []
        # primer enganche de un tramo: la octava se puede corregir enseguida;
        # tras un reenganche (cambio de tempo, octava) hay que esperar
        self._octave_block_until = t_now if fresh else t_now + self.p.octave_cooldown_s
        if self.first_lock_t is None:
            self.first_lock_t = t_now

    def reset(self) -> None:
        """Vuelve a ACQUIRING sin recordar el período anterior."""
        self.state = TrackerState.ACQUIRING
        self.period = None
        self.next_beat = None
        self._fresh = True
        self._stable_ref = None
        self._retempo_since = None
        self._retempo_kind = None
        self._octave_block_until = -math.inf
        self._octave_ev = []
        self.unmatched_streak = 0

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
        for o in onsets:
            self._recent_onsets.append(o.t)
        cut = t_now - max(self.p.acquire_onsets_s, 8.0)
        while self._recent_onsets and self._recent_onsets[0] < cut:
            self._recent_onsets.pop(0)
        if self.state == TrackerState.ACQUIRING:
            for o in onsets:
                self.last_onset_t = o.t
                self.strength_level = max(o.strength, self.strength_level * 0.97)
            if tempo is None or tempo.confidence < self.p.acquire_confidence:
                self._stable_ref = None
                return []
            # estabilidad: mismo tempo (±4 %) durante acquire_stable_s
            if self._stable_ref is None or abs(tempo.period / self._stable_ref[0] - 1) > 0.04:
                self._stable_ref = (tempo.period, t_now)
            # ataques reales: al menos acquire_min_onsets en la ventana (que se
            # estira a 3,5 períodos para tempos lentos) y uno reciente
            win = max(self.p.acquire_onsets_s, 3.5 * tempo.period)
            n_recent = sum(1 for x in self._recent_onsets if x >= t_now - win)
            recent = (t_now - self.last_onset_t) < 1.5 and n_recent >= self.p.acquire_min_onsets
            if recent and t_now - self._stable_ref[1] >= self.p.acquire_stable_s:
                self._acquire(t_now, tempo.period, odf_history)
                self._stable_ref = None
            else:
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
            if kind == "octave":  # lo decide octave_update (evidencia de compás)
                kind = None
            if kind is None:
                self._retempo_since = None
                self._retempo_kind = None
            else:
                if self._retempo_since is None or kind != self._retempo_kind:
                    self._retempo_since = t_now
                    self._retempo_kind = kind
                hold = self.p.retempo_hold_s
                if t_now - self._retempo_since >= hold:
                    self._acquire(t_now, tempo.period, odf_history)
                    self.retempo_events += 1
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

    def octave_update(
        self,
        t_now: float,
        scores: dict[float, float],
        odf_history: np.ndarray,
        presence: float | None = None,
        est_mult: float | None = None,
        presence_half: float | None = None,
    ) -> bool:
        """Evidencia de octava de una estimación nueva.

        ``scores``: {multiplicador de tempo: puntaje}, con 1.0 = período actual,
        2.0 = el doble de tempo, 0.5 = la mitad y, si el estimador eligió otro
        tempo sin relación de octava (p. ej. 2,5x: un patrón que se repite
        cada 2,5 negras), también ese. ``presence``: presencia de ataques en
        los beats actuales. ``est_mult``: tempo elegido por el estimador
        dividido por el actual. ``presence_half``: presencia de ataques en los
        beats de la mitad de tempo. Devuelve True si saltó.
        """
        if self.state != TrackerState.LOCKED or self.period is None or 1.0 not in scores:
            return False
        cur = scores[1.0]
        alts = {m: s for m, s in scores.items() if m != 1.0 and s is not None}
        if cur is None or not alts:
            return False
        m, s_alt = max(alts.items(), key=lambda kv: kv[1])
        agree = est_mult is not None and abs(est_mult / m - 1) <= 0.04
        den = max(abs(s_alt), abs(cur), 1e-3)
        self._octave_ev.append((t_now, m, (s_alt - cur) / den, agree))
        w = self.p.octave_window_s
        while self._octave_ev and self._octave_ev[0][0] < t_now - w:
            self._octave_ev.pop(0)
        if self._octave_ev[0][0] > t_now - 0.75 * w:
            return False
        n = len(self._octave_ev)
        same = sum(abs(e[1] / m - 1) <= 0.04 for e in self._octave_ev) / n
        agreed = sum(e[3] for e in self._octave_ev) / n >= 0.75
        adv = float(np.mean([e[2] for e in self._octave_ev]))
        if agreed:
            blocked = t_now < self._octave_block_until - (self.p.octave_cooldown_s - self.p.octave_agree_cooldown_s)
        else:
            blocked = t_now < self._octave_block_until
        if m == 0.5 and presence is not None and presence >= self.p.octave_half_presence:
            # los beats actuales tienen ataques: bajar a la mitad solo si
            # supervisor y compás coinciden y los beats nuevos también tienen
            # ataques (si no, es un patrón de dos compases, p. ej. silencios)
            half_ok = presence_half is not None and presence_half >= self.p.octave_half_presence
            if not (agreed and half_ok):
                blocked = True
        if not blocked and same >= 0.75 and adv >= self.p.octave_threshold:
            self._acquire(t_now, self.period / m, odf_history)
            self._octave_block_until = t_now + self.p.octave_cooldown_s
            if all(abs(m / k - 1) > 0.04 for k in (0.5, 2.0)):
                self.retempo_events += 1  # otra familia de tempo: cambio de tempo
            return True
        return False

    def resync(self, t: float) -> None:
        """Hace que el beat más cercano a ``t`` sea el "1"."""
        if self.period is None or self.next_beat is None:
            return
        k = round((t - self.next_beat) / self.period)
        self.downbeat_offset = self.next_count + k
