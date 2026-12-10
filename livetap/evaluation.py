"""Métricas de beat tracking contra ground truth."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .engine import EngineConfig, OfflineResult, run_offline


def match_beats(est: np.ndarray, ref: np.ndarray, tol: float = 0.07) -> list[tuple[int, int]]:
    """Emparejamiento 1 a 1 greedy (por cercanía) dentro de ±tol."""
    pairs = []
    used = set()
    j0 = 0
    for i, t in enumerate(est):
        while j0 < len(ref) and ref[j0] < t - tol:
            j0 += 1
        best, best_d = None, tol + 1e-9
        j = j0
        while j < len(ref) and ref[j] <= t + tol:
            d = abs(ref[j] - t)
            if j not in used and d <= best_d:
                best, best_d = j, d
            j += 1
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def f_measure(est: np.ndarray, ref: np.ndarray, tol: float = 0.07) -> tuple[float, float, float]:
    if len(est) == 0 or len(ref) == 0:
        return 0.0, 0.0, 0.0
    m = len(match_beats(est, ref, tol))
    p, r = m / len(est), m / len(ref)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return f, p, r


def lock_time(est: np.ndarray, ref: np.ndarray, start: float = 0.0, tol: float = 0.07, consecutive: int = 4) -> float | None:
    """Segundos desde ``start`` hasta el primer beat estimado que, junto con
    los ``consecutive``-1 siguientes, coincide con la referencia."""
    matched = np.zeros(len(est), dtype=bool)
    for i, _ in match_beats(est, ref, tol):
        matched[i] = True
    idx = np.nonzero(est >= start)[0]
    for k in idx:
        if k + consecutive <= len(est) and matched[k : k + consecutive].all():
            return float(est[k] - start)
    return None


@dataclass
class FileReport:
    name: str
    f: float
    f_after_lock: float
    lock_s: float | None
    relock_s: list[float | None]
    bpm_ref: list[float]
    bpm_est: list[float | None]
    mean_offset_ms: float
    downbeat_ok: float  # fracción de beats emparejados con el número correcto (informativo)
    rt_factor: float


def evaluate(samples: np.ndarray, sr: int, truth: dict, cfg: EngineConfig | None = None, name: str = "") -> tuple[FileReport, OfflineResult]:
    res = run_offline(samples, sr, cfg)
    est = res.beat_times
    ref = np.asarray(truth["beats"])
    nums_ref = truth.get("numbers")
    f, _, _ = f_measure(est, ref)
    lk = lock_time(est, ref, start=0.0)
    if lk is not None:
        t_lock = lk
        f2, _, _ = f_measure(est[est >= t_lock], ref[ref >= t_lock - 0.07])
    else:
        f2 = 0.0
    segs = truth.get("segments", [[0.0, None]])
    relock = []
    bpm_ref, bpm_est = [], []
    for si, (t0, bpm) in enumerate(segs):
        t1 = segs[si + 1][0] if si + 1 < len(segs) else ref[-1] + 1
        relock.append(lock_time(est, ref, start=t0))
        bpm_ref.append(bpm)
        # BPM estimado: IBI mediano en la segunda mitad del segmento
        mid = t0 + 0.5 * (t1 - t0)
        sel = est[(est >= mid) & (est < t1)]
        bpm_est.append(60.0 / float(np.median(np.diff(sel))) if len(sel) > 2 else None)
    pairs = match_beats(est, ref)
    offs = [est[i] - ref[j] for i, j in pairs]
    mean_off = 1000 * float(np.mean(offs)) if offs else float("nan")
    if nums_ref and pairs:
        ok = sum(1 for i, j in pairs if res.beats[i].number == nums_ref[j])
        db = ok / len(pairs)
    else:
        db = float("nan")
    rep = FileReport(name, f, f2, lk, relock, bpm_ref, bpm_est, mean_off, db, res.realtime_factor)
    return rep, res


def evaluate_file(wav: str | Path, cfg: EngineConfig | None = None) -> tuple[FileReport, OfflineResult]:
    wav = Path(wav)
    truth = json.loads(wav.with_suffix(".json").read_text())
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return evaluate(x.mean(axis=1), sr, truth, cfg, wav.stem)
