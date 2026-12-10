"""Genera WAVs sintéticos tipo guitarra con ground truth (.json al lado).

Uso:
    python tools/synth_patterns.py                 # suite estándar en data/synth
    python tools/synth_patterns.py --out otra/carpeta --seconds 20
    python tools/synth_patterns.py --pattern corcheas --bpm 120 --bars 16 --out data/x
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livetap.synth import PATTERNS, generate, standard_suite  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seconds", type=float, default=30.0, help="duración aprox. de cada caso de la suite")
    ap.add_argument("--pattern", choices=sorted(PATTERNS), help="generar un solo caso")
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--distortion", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    if args.pattern:
        cases = [(f"{args.pattern}_{args.bpm:g}", dict(pattern=args.pattern, segments=[(args.bpm, args.bars)],
                                                       seed=args.seed, distortion=args.distortion))]
    else:
        cases = standard_suite(args.seconds)
    for name, kw in cases:
        res = generate(**kw)
        res.save(out / f"{name}.wav")
        print(f"{name:<24} {len(res.audio) / res.samplerate:6.1f} s  {len(res.beats):4d} beats")
    print(f"\n{len(cases)} archivos en {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
