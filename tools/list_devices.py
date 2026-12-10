"""Lista los dispositivos de entrada (resalta ASIO) y opcionalmente prueba uno.

Uso:
    python tools/list_devices.py
    python tools/list_devices.py --probe                 # primer ASIO, canal 1, 2 s
    python tools/list_devices.py --probe --device 8 --channel 2 --seconds 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from livetap.audio.devices import format_device_table  # noqa: E402


def probe(device, channel: int, seconds: float, samplerate: int, blocksize: int) -> int:
    from livetap.audio.asio_input import AsioInput

    src = AsioInput(device, channel, samplerate, blocksize)
    print(f"\nProbando: {src.description}")
    t_open = time.perf_counter()
    src.start()
    blocks = []
    t_first = None
    try:
        while True:
            r = src.read(blocksize, timeout=2.0)
            if r is None:
                print("  (sin datos en 2 s: el driver no entrega audio)")
                break
            if t_first is None:
                t_first = time.perf_counter()
            else:
                blocks.append(r[1])  # el primer bloque marca el inicio de la medición
            if time.perf_counter() - t_first >= seconds:
                break
    finally:
        t_end = time.perf_counter()
        src.stop()
    if not blocks:
        return 1
    x = np.concatenate(blocks)
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    db = lambda v: 20 * np.log10(max(v, 1e-12))  # noqa: E731
    elapsed = t_end - t_first
    print(f"  arranque del stream {1000 * (t_first - t_open):.0f} ms · "
          f"{len(x)} muestras en {elapsed:.2f} s ({len(x) / elapsed:.0f} muestras/s)")
    print(f"  RMS {db(rms):.1f} dBFS · pico {db(peak):.1f} dBFS · pérdidas {src.overflows}")
    if peak == 0.0:
        print("  ⚠ Señal en cero absoluto: el canal no tiene una entrada activa en ASIO4ALL "
              "(abrí su panel y activá la placa/entrada correcta).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="abrir un stream corto y medir nivel")
    ap.add_argument("--device")
    ap.add_argument("--channel", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--blocksize", type=int, default=256)
    args = ap.parse_args(argv)
    print(format_device_table())
    if args.probe:
        return probe(args.device, args.channel, args.seconds, args.samplerate, args.blocksize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
