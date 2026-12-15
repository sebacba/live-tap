"""Generador de patrones rítmicos sintéticos tipo guitarra con ground truth.

Cuerdas por Karplus-Strong (filtro IIR vía ``lfilter``), acordes de quinta
rasgueados, palm mute, distorsión opcional, jitter humano y ruido de fondo.
Los beats de referencia siguen la grilla métrica (también durante silencios).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

# (posición en negras dentro del compás, acento 0..1, tipo: open | mute | rest)
Event = tuple[float, float, str]

_CORCHEAS = [(i * 0.5, 1.0 if i == 0 else (0.85 if i % 2 == 0 else 0.55), "mute") for i in range(8)]

PATTERNS: dict[str, list[list[Event]]] = {
    "negras": [[(0, 1.0, "open"), (1, 0.8, "open"), (2, 0.85, "open"), (3, 0.8, "open")]],
    "corcheas": [_CORCHEAS],
    "sincopa": [
        [(0, 1.0, "open"), (1, 0.75, "mute"), (1.5, 0.8, "open"), (2.5, 0.8, "open"), (3, 0.7, "mute"), (3.5, 0.75, "open")]
    ],
    "silencios": [
        _CORCHEAS,
        [(0, 1.0, "open"), (1, 0.8, "open"), (2, 0.0, "rest")],
    ],
    # negra-corchea-negra-corchea-negra (ataques en 0, 1, 1,5, 2,5 y 3) con
    # golpes de púa de fuerza pareja: el patrón de las pruebas reales. Cada
    # ataque cae en la grilla de corcheas y la mitad no cae en una negra, así
    # que contar cada golpe lleva a marcar el doble del tempo.
    "ncncn": [[(0, 1.0, "open"), (1, 0.95, "open"), (1.5, 0.95, "open"), (2.5, 0.95, "open"), (3, 0.95, "open")]],
}

CHORDS = {  # quintas: raíz, quinta, octava (Hz)
    "E5": (82.41, 123.47, 164.81),
    "A5": (110.00, 164.81, 220.00),
    "D5": (146.83, 220.00, 293.66),
}
_PROGRESSION = ["E5", "E5", "A5", "D5"]


def _ks_string(f0: float, sr: int, n: int, rng: np.random.Generator, damping: float) -> np.ndarray:
    N = int(round(sr / f0))
    exc = rng.uniform(-1, 1, N)
    exc = lfilter([0.5, 0.5], [1.0], exc)  # púa un poco más oscura
    x = np.zeros(n)
    x[:N] = exc
    a = np.zeros(N + 2)
    a[0] = 1.0
    a[N] = a[N + 1] = -0.5 * damping
    return lfilter([1.0], a, x)


class _NoteBank:
    """Renderiza y cachea cada (acorde, tipo, variante)."""

    def __init__(self, sr: int, seed: int):
        self.sr = sr
        self.rng = np.random.default_rng(seed + 1000)
        self.cache: dict[tuple[str, str, int], np.ndarray] = {}
        self._lp = butter(2, 900, btype="lowpass", fs=sr, output="sos")

    def get(self, chord: str, kind: str, variant: int) -> np.ndarray:
        key = (chord, kind, variant)
        if key not in self.cache:
            sr = self.sr
            dur = 0.35 if kind == "mute" else 1.6
            n = int(dur * sr)
            out = np.zeros(n + int(0.03 * sr))
            damping = 0.985 if kind == "mute" else 0.9985
            for s, f in enumerate(CHORDS[chord]):
                delay = int((0.006 * s + self.rng.uniform(0, 0.002)) * sr)  # rasgueo hacia abajo
                out[delay : delay + n] += _ks_string(f, sr, n, self.rng, damping)
            if kind == "mute":
                out = sosfilt(self._lp, out)
                out *= np.exp(-np.arange(len(out)) / (0.08 * sr))
            out /= np.max(np.abs(out)) + 1e-12
            self.cache[key] = out
        return self.cache[key]


@dataclass
class SynthResult:
    audio: np.ndarray
    samplerate: int
    beats: list[float]  # tiempos de beat de referencia (s)
    numbers: list[int]  # 1..4
    segments: list[tuple[float, float]]  # (inicio s, bpm)
    meta: dict = field(default_factory=dict)

    def save(self, wav_path: str | Path) -> None:
        import soundfile as sf

        wav_path = Path(wav_path)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), self.audio, self.samplerate, subtype="PCM_16")
        truth = {
            "samplerate": self.samplerate,
            "beats": self.beats,
            "numbers": self.numbers,
            "segments": self.segments,
            **self.meta,
        }
        wav_path.with_suffix(".json").write_text(json.dumps(truth, indent=1))


def generate(
    pattern: str,
    segments: list[tuple[float, int]],
    samplerate: int = 48000,
    seed: int = 0,
    jitter_ms: float = 5.0,
    noise_dbfs: float = -65.0,
    distortion: float = 0.0,
    lead_in_s: float = 0.5,
    tail_s: float = 1.0,
    level_dbfs: float = -12.0,
) -> SynthResult:
    """``segments``: lista de (bpm, compases) o (bpm, compases, patrón). El
    tempo cambia en el borde del compás. El patrón ``"pausa"`` es silencio sin
    beats de referencia (separa tramos: el guitarrista para y vuelve a tocar)."""
    sr = samplerate
    rng = np.random.default_rng(seed)
    bank = _NoteBank(sr, seed)

    beats: list[float] = []
    numbers: list[int] = []
    seg_info: list[tuple[float, float]] = []
    events: list[tuple[float, float, str, str]] = []  # (t, acento, tipo, acorde)
    t_bar = lead_in_s
    bar_idx = 0
    for seg in segments:
        bpm, n_bars = seg[0], seg[1]
        bars = PATTERNS[seg[2] if len(seg) > 2 else pattern] if (len(seg) < 3 or seg[2] != "pausa") else None
        T = 60.0 / bpm
        if bars is None:
            t_bar += n_bars * 4 * T
            continue
        seg_info.append((t_bar, float(bpm)))
        for _ in range(n_bars):
            chord = _PROGRESSION[(bar_idx // 2) % len(_PROGRESSION)]
            for b in range(4):
                beats.append(t_bar + b * T)
                numbers.append(b + 1)
            for pos, acc, kind in bars[bar_idx % len(bars)]:
                events.append((t_bar + pos * T, acc, kind, chord))
            t_bar += 4 * T
            bar_idx += 1
    total = int((t_bar + tail_s) * sr)
    audio = np.zeros(total)

    events.sort(key=lambda e: e[0])
    for i, (t, acc, kind, chord) in enumerate(events):
        if kind == "rest":
            continue
        t_j = t + rng.normal(0, jitter_ms / 1000.0)
        start = max(0, int(t_j * sr))
        note = bank.get(chord, kind, int(rng.integers(0, 3)))
        # cortar cuando empieza el próximo evento (la mano apaga la cuerda)
        t_next = events[i + 1][0] if i + 1 < len(events) else t + 2.0
        length = min(len(note), max(1, int((t_next - t_j) * sr) + int(0.01 * sr)))
        seg = note[:length].copy()
        fade = min(int(0.01 * sr), length)
        seg[-fade:] *= np.linspace(1, 0, fade)
        gain = acc * rng.uniform(0.9, 1.1)
        end = min(total, start + length)
        audio[start:end] += gain * seg[: end - start]

    if distortion > 0:
        audio = np.tanh(distortion * audio) / np.tanh(distortion)
    peak = np.max(np.abs(audio)) + 1e-12
    audio *= 10 ** (level_dbfs / 20) / peak
    audio += rng.normal(0, 10 ** (noise_dbfs / 20), total)
    return SynthResult(
        audio.astype(np.float32),
        sr,
        beats,
        numbers,
        seg_info,
        {"pattern": pattern, "distortion": distortion, "jitter_ms": jitter_ms},
    )


def bars_for(bpm: float, seconds: float) -> int:
    return max(2, int(round(seconds * bpm / 240.0)))


def standard_suite(seconds: float = 30.0) -> list[tuple[str, dict]]:
    """Conjunto estándar de casos: (nombre, kwargs de ``generate``)."""
    cases: list[tuple[str, dict]] = []
    for bpm in (70, 80, 100, 120, 140, 160, 180):
        for pat in ("negras", "corcheas", "sincopa", "silencios"):
            cases.append((f"{pat}_{bpm}", dict(pattern=pat, segments=[(bpm, bars_for(bpm, seconds))], seed=bpm)))
    for bpm in (100, 140):
        cases.append(
            (f"corcheas_dist_{bpm}", dict(pattern="corcheas", segments=[(bpm, bars_for(bpm, seconds))], seed=bpm + 1, distortion=8.0))
        )
    cases.append(("cambio_90_130", dict(pattern="corcheas", segments=[(90, bars_for(90, 20)), (130, bars_for(130, 20))], seed=7)))
    cases.append(("cambio_140_100", dict(pattern="corcheas", segments=[(140, bars_for(140, 20)), (100, bars_for(100, 20))], seed=8)))
    cases.append(("cambio_negras_80_120", dict(pattern="negras", segments=[(80, bars_for(80, 20)), (120, bars_for(120, 20))], seed=9)))
    for bpm in PATTERN_TEMPOS:
        cases.append((f"ncncn_{bpm}", dict(pattern="ncncn", segments=[(bpm, bars_for(bpm, seconds))], seed=bpm + 2)))
    # dos tramos separados por 6 s de silencio, con tempos distintos: el
    # segundo tiene que engancharse de cero (sin arrastrar el tempo anterior)
    cases.append(("tramos_160_105", dict(pattern="ncncn", segments=[
        (160, bars_for(160, 15)), (60, 1, "pausa"), (105, bars_for(105, 15))], seed=11)))
    return cases


# tempos de los sintéticos del patrón real (negra-corchea-negra-corchea-negra)
PATTERN_TEMPOS = (90, 105, 120, 140, 160, 175)
