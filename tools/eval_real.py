"""Regresión sobre grabaciones reales etiquetadas (tools/real_labels.json).

Uso:
    python tools/eval_real.py                      # todas las grabaciones etiquetadas
    python tools/eval_real.py --dir recordings -v  # + traza de estados y tramos detectados

Corre el mismo ``Processor`` que en vivo (con la calibración de la compuerta
de 2 s, como la entrada ASIO) y reporta, por tramo etiquetado:

    BPM med   mediana del BPM del tracker mientras está enganchado en el tramo
    oct       ok si la mediana está dentro de la tolerancia del BPM esperado;
              x2 / /2 si está en la octava equivocada
    t0        primer ataque dentro del tramo etiquetado (inicio efectivo)
    lock s    segundos desde t0 hasta enganchar con el BPM correcto (±tol)
              y sostenerlo 2 s seguidos
    ok%       fracción del tramo enganchado con el BPM correcto

Y por archivo: si el tracker enganchó antes del primer ataque real (ruido en
el silencio inicial). Los tramos ✔ (confirmados) deciden el resultado global.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from livetap.engine import EngineConfig, Processor  # noqa: E402
from livetap.dsp.tracker import TrackerState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOLD_OK_S = 2.0


def run_trace(path: Path, calibrate_s: float, cfg_kw: dict | None = None):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    cfg = EngineConfig(calibrate_s=calibrate_s, **(cfg_kw or {}))
    proc = Processor(sr, cfg)
    hop = cfg.hop
    ts, states, bpms, est = [], [], [], []
    onsets = []
    n = len(x) - len(x) % hop
    for s in range(0, n, hop):
        o, _ = proc.process_hop(x[s : s + hop])
        if o is not None:
            onsets.append(o.t)
        tr = proc.tracker
        t = proc.frame_time(proc.pos)
        ts.append(t)
        st = proc.state_name()
        states.append(st)
        bpms.append(60.0 / tr.period if tr.period and st in ("LOCKED", "HOLD") else np.nan)
        te = proc.tempo_estimate
        est.append(te.bpm if te else np.nan)
    proc.segments.flush()
    return dict(t=np.array(ts), state=np.array(states), bpm=np.array(bpms), est=np.array(est),
                onsets=np.array(onsets), segments=list(proc.segments.segments),
                gate_dbfs=proc.gate.threshold_dbfs, noise_dbfs=proc.gate.noise_dbfs)


def octave_label(bpm: float, ref: float, tol: float) -> str:
    if not np.isfinite(bpm):
        return "—"
    for m, name in ((1.0, "ok"), (2.0, "x2"), (0.5, "/2"), (1.5, "x1.5"), (2 / 3, "x2/3")):
        if abs(bpm / (ref * m) - 1) <= tol:
            return name
    return f"{bpm / ref:.2f}"


def eval_segment(tr: dict, seg: dict) -> dict:
    t = tr["t"]
    # inicio efectivo: primer ataque dentro del tramo etiquetado (las
    # etiquetas son aproximadas, ±1 s)
    on = tr["onsets"][(tr["onsets"] >= seg["start"] - 1.0) & (tr["onsets"] < seg["end"])]
    t0 = float(on[0]) if len(on) and not seg.get("continues") else seg["start"]
    seg = dict(seg, start=t0)
    sel = (t >= seg["start"]) & (t < seg["end"])
    locked = sel & (tr["state"] == "LOCKED")
    med = float(np.median(tr["bpm"][locked])) if locked.any() else float("nan")
    est = tr["est"][sel]
    est_med = float(np.nanmedian(est)) if np.isfinite(est).any() else float("nan")
    out = dict(med=med, est_med=est_med, locked_frac=locked.sum() / max(1, sel.sum()), t0=t0)
    ref = seg.get("bpm")
    if ref is None:
        out.update(oct="?", lock_s=None, ok_frac=float("nan"))
        return out
    tol = seg.get("tol", 0.04)
    good = sel & (tr["state"] == "LOCKED") & (np.abs(tr["bpm"] / ref - 1) <= tol)
    out["oct"] = octave_label(med, ref, tol)
    out["ok_frac"] = good.sum() / max(1, sel.sum())
    # primer instante desde el que se sostiene "bien" HOLD_OK_S
    fr = 1.0 / np.median(np.diff(t))
    need = int(HOLD_OK_S * fr)
    idx = np.nonzero(sel)[0]
    g = good[idx]
    lock_s = None
    run = 0
    for k in range(len(g)):
        run = run + 1 if g[k] else 0
        if run >= need:
            lock_s = float(t[idx[k - need + 1]] - seg["start"])
            break
    out["lock_s"] = lock_s
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(ROOT / "tools" / "real_labels.json"))
    ap.add_argument("--dir", default=str(ROOT / "recordings"))
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--bias-bpm", type=float, default=None, help="centro del sesgo de tempo")
    ap.add_argument("files", nargs="*", help="solo estos archivos (nombre)")
    args = ap.parse_args(argv)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    calib = labels.get("calibrate_s", 2.0)
    failures = []
    print(f"{'archivo / tramo':<34} {'ref':>5} {'BPM med':>8} {'est med':>8} {'oct':>5} {'t0':>6} {'lock s':>7} {'ok%':>5} {'eng%':>5}")
    for name, segs in labels["files"].items():
        if args.files and name not in args.files:
            continue
        path = Path(args.dir) / name
        if not path.exists():
            print(f"{name}: no existe, se omite")
            continue
        tr = run_trace(path, calib, {"bias_bpm": args.bias_bpm} if args.bias_bpm else None)
        # enganche en el silencio inicial: antes del primer ataque del primer tramo
        first_seg = tr["segments"][0].start if tr["segments"] else None
        if segs:
            first_seg = min(first_seg or np.inf, segs[0]["start"])
        lk = tr["t"][tr["state"] == "LOCKED"]
        first_lock = float(lk[0]) if len(lk) else None
        false_lock = first_lock is not None and first_seg is not None and first_lock < first_seg - 0.25
        print(f"{name}  compuerta {tr['gate_dbfs']:.1f} dBFS (ruido {tr['noise_dbfs'] or float('nan'):.1f})  "
              f"1er tramo {first_seg if first_seg is not None else float('nan'):.1f} s · 1er enganche "
              f"{first_lock if first_lock is not None else float('nan'):.1f} s"
              f"{'  ¡ENGANCHE EN SILENCIO!' if false_lock else ''}")
        if false_lock:
            failures.append(f"{name}: enganche en silencio a {first_lock:.1f} s")
        for seg in segs:
            r = eval_segment(tr, seg)
            mark = "✔" if seg.get("confirmed") else " "
            ref = seg.get("bpm")
            lab = f"  {mark} {seg['start']:5.1f}–{seg['end']:5.1f} s"
            lock = f"{r['lock_s']:7.1f}" if r["lock_s"] is not None else "     —"
            okp = f"{100 * r['ok_frac']:5.0f}" if np.isfinite(r["ok_frac"]) else "    —"
            print(f"{lab:<34} {ref if ref else '?':>5} {r['med']:8.1f} {r['est_med']:8.1f} {r['oct']:>5} {r['t0']:6.1f} {lock:>7} {okp} {100 * r['locked_frac']:5.0f}")
            if seg.get("confirmed"):
                if r["oct"] != "ok":
                    failures.append(f"{name} {seg['start']:.0f}-{seg['end']:.0f}: octava {r['oct']}")
                elif r["lock_s"] is None or r["lock_s"] > 5.0:
                    failures.append(f"{name} {seg['start']:.0f}-{seg['end']:.0f}: engancha tarde ({r['lock_s']})")
        if args.verbose or not segs:
            for s in tr["segments"]:
                print(f"     tramo detectado {s.start:6.1f} s · {s.duration:5.1f} s · "
                      f"{s.bpm if s.bpm else float('nan'):6.1f} BPM · {100 * s.locked_frac:3.0f} % enganchado")
        if args.verbose:
            st, t, b = tr["state"], tr["t"], tr["bpm"]
            ch = np.nonzero(np.r_[True, (st[1:] != st[:-1]) | (np.abs(np.nan_to_num(b[1:]) - np.nan_to_num(b[:-1])) > 3)])[0]
            print("     traza:", ", ".join(f"{t[i]:.1f} {st[i][:4]} {b[i]:.0f}" for i in ch[:80]))
    print()
    if failures:
        print("FALLAS (tramos confirmados / silencio):")
        for f in failures:
            print("  -", f)
    else:
        print("OK: tramos confirmados en octava correcta, enganche ≤ 5 s, sin enganche en silencio.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
