"""Evalúa el beat tracker sobre WAVs con ground truth (.json al lado).

Uso:
    python tools/evaluate.py                       # todo data/synth
    python tools/evaluate.py data/synth/corcheas_120.wav --verbose

Métricas:
    F        F-measure ±70 ms sobre todo el archivo (incluye el tiempo hasta enganchar)
    F_lock   F-measure desde que engancha
    lock     segundos hasta 4 beats seguidos correctos
    relock   para archivos con cambio de tempo: segundos desde el cambio hasta reenganchar
    BPM      BPM estimado (IBI mediano, 2ª mitad de cada segmento) vs referencia
    off      desfase medio de los beats emparejados (ms, + = tarde)
    "1"      fracción de beats con el número 1-4 correcto (informativo: el 1 es cíclico)
    CPU      fracción de un núcleo usada por el DSP
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from livetap.engine import EngineConfig  # noqa: E402
from livetap.evaluation import evaluate_file  # noqa: E402


def _fmt(x, spec="5.2f", none="  —  "):
    return none if x is None else format(x, spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=["data/synth"])
    ap.add_argument("--two-band", action="store_true")
    ap.add_argument("--offset-ms", type=float, default=None, help="onset_time_offset en ms")
    ap.add_argument("--bias-bpm", type=float, default=None, help="centro del sesgo de tempo")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(p.glob("*.wav")) if p.is_dir() else [p]
    files = [f for f in files if f.with_suffix(".json").exists()]
    if not files:
        print("No hay WAVs con .json. Generalos con: python tools/synth_patterns.py")
        return 1

    cfg_kw = {}
    if args.bias_bpm is not None:
        cfg_kw["bias_bpm"] = args.bias_bpm
    if args.offset_ms is not None:
        cfg_kw["onset_time_offset_s"] = args.offset_ms / 1000
    print(f"{'archivo':<24} {'F':>5} {'F_lock':>6} {'lock s':>6} {'relock s':>12} {'BPM ref→est':>22} {'off ms':>7} {'1-ok':>5} {'CPU %':>6}")
    rows = []
    for f in files:
        rep, res = evaluate_file(f, EngineConfig(two_band=args.two_band, **cfg_kw))
        rows.append(rep)
        relock = " ".join(_fmt(r, "4.1f", " — ") for r in rep.relock_s[1:]) or "  "
        bpms = " ".join(f"{r:g}→{_fmt(e, '.1f', '—')}" for r, e in zip(rep.bpm_ref, rep.bpm_est))
        print(f"{rep.name:<24} {rep.f:5.2f} {rep.f_after_lock:6.2f} {_fmt(rep.lock_s, '6.2f', '   —  ')} {relock:>12} "
              f"{bpms:>22} {rep.mean_offset_ms:7.1f} {rep.downbeat_ok:5.2f} {100 * rep.rt_factor:6.2f}")
        if args.verbose:
            print("   estados:", ", ".join(f"{t:.2f}s {s}" for t, s in res.state_trace))
            tt = res.tempo_trace
            for t, bpm, c in tt[:: max(1, len(tt) // 12)]:
                print(f"   t={t:6.2f} bpm={bpm:6.1f} conf={c:.2f}")
    fs = np.array([r.f for r in rows])
    locks = [r.lock_s for r in rows]
    nolock = sum(1 for x in locks if x is None)
    ok_locks = [x for x in locks if x is not None]
    print(f"\nResumen: {len(rows)} archivos · F media {fs.mean():.3f} · F_lock media "
          f"{np.mean([r.f_after_lock for r in rows]):.3f} · lock mediana "
          f"{np.median(ok_locks) if ok_locks else float('nan'):.2f} s (máx {max(ok_locks) if ok_locks else float('nan'):.2f}) · sin enganche: {nolock} · "
          f"CPU media {100 * np.mean([r.rt_factor for r in rows]):.2f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
