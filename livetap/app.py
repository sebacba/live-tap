"""Live Tap: metrónomo visual que sigue el pulso de la guitarra.

Ejemplos:
    python -m livetap --list-devices
    python -m livetap                         # primer dispositivo ASIO, canal 1
    python -m livetap --device ASIO4ALL --channel 2 --record
    python -m livetap --file data/synth/corcheas_120.wav --play
"""
from __future__ import annotations

import argparse
import sys

from .engine import EngineConfig


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="livetap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-devices", action="store_true", help="listar dispositivos de entrada y salir")
    ap.add_argument("--device", help="índice o parte del nombre (por defecto: primer dispositivo ASIO)")
    ap.add_argument("--channel", type=int, default=1, help="canal de entrada, desde 1 (por defecto 1)")
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--blocksize", type=int, default=256, help="tamaño de buffer ASIO (256; subir a 512 si hay cortes)")
    ap.add_argument("--file", help="usar un WAV en lugar de la entrada en vivo")
    ap.add_argument("--play", action="store_true", help="con --file: reproducir el audio mientras se analiza")
    ap.add_argument("--record", nargs="?", const="auto", metavar="RUTA",
                    help="grabar la sesión en vivo (por defecto recordings/sesion-FECHA.wav)")
    ap.add_argument("--latency-offset-ms", type=float, default=20.0,
                    help="adelanto de la pantalla en ms (latencia de monitor + ajuste). Se cambia con +/-")
    ap.add_argument("--calibrate-s", type=float, default=None,
                    help="segundos midiendo el ruido al inicio (vivo: 2, archivo: 0)")
    ap.add_argument("--bpm-min", type=float, default=50.0)
    ap.add_argument("--bpm-max", type=float, default=220.0)
    ap.add_argument("--bias-bpm", type=float, default=135.0, help="tempo 'típico' para resolver la octava")
    ap.add_argument("--two-band", action="store_true", help="ODF de dos bandas (más peso al palm mute)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_devices:
        from .audio.devices import format_device_table

        print(format_device_table())
        return 0

    cfg = EngineConfig(
        two_band=args.two_band,
        bpm_min=args.bpm_min,
        bpm_max=args.bpm_max,
        bias_bpm=args.bias_bpm,
    )
    recorder = None
    if args.file:
        from .audio.file_input import FileInput

        source = FileInput(args.file, realtime=True, play=args.play)
        cfg.calibrate_s = args.calibrate_s if args.calibrate_s is not None else 0.0
    else:
        from .audio.asio_input import AsioInput

        try:
            source = AsioInput(args.device, args.channel, args.samplerate, args.blocksize)
        except Exception as exc:  # noqa: BLE001
            print(f"No se pudo abrir la entrada de audio: {exc}", file=sys.stderr)
            print("Probá: python -m livetap --list-devices", file=sys.stderr)
            return 2
        cfg.calibrate_s = args.calibrate_s if args.calibrate_s is not None else 2.0
        if args.record:
            from .audio.recorder import WavRecorder, default_recording_path

            path = default_recording_path() if args.record == "auto" else args.record
            recorder = WavRecorder(path, source.samplerate)
            print(f"Grabando en {recorder.path}")

    print(source.description)
    from .engine import Engine
    from .ui.display import Display

    engine = Engine(source, cfg, recorder)
    Display(engine, latency_offset_ms=args.latency_offset_ms).run()
    if engine.error is not None:
        print(f"Error en el hilo de audio: {engine.error!r}", file=sys.stderr)
        return 1
    if engine.audio_s > 0:
        print(f"Audio procesado {engine.audio_s:.1f} s · CPU del hilo DSP {engine.cpu_s:.2f} s "
              f"({100 * engine.cpu_s / engine.audio_s:.1f} % de un núcleo) · pérdidas {source.overflows}")
    report = format_segments(engine.processor.segments.segments)
    print(report)
    if recorder is not None:
        from pathlib import Path

        txt = Path(recorder.path).with_suffix(".tramos.txt")
        txt.write_text(report + "\n", encoding="utf-8")
        print(f"Tramos guardados en {txt}")
    return 0


def format_segments(segments) -> str:
    """Tabla de tramos: inicio, duración, BPM promedio y % del tiempo enganchado."""
    lines = ["Tramos  (inicio · duración · BPM promedio · enganchado)"]
    if not segments:
        lines.append("  (ninguno)")
    for i, seg in enumerate(segments, 1):
        bpm = f"{seg.bpm:6.1f}" if seg.bpm is not None else "    —"
        lines.append(f"  #{i:<2} {seg.start:7.1f} s · {seg.duration:5.1f} s · {bpm} BPM · {100 * seg.locked_frac:3.0f} %")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
