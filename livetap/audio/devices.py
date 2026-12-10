"""Acceso a sounddevice con ASIO habilitado y utilidades de dispositivos.

El wheel de sounddevice trae dos builds de PortAudio; el que tiene ASIO se
carga solo si la variable SD_ENABLE_ASIO está definida *antes* del import.
Todo el proyecto importa sounddevice a través de este módulo.
"""
from __future__ import annotations

import os

os.environ.setdefault("SD_ENABLE_ASIO", "1")

import sounddevice as sd  # noqa: E402


def hostapi_name(device_index: int) -> str:
    info = sd.query_devices(device_index)
    return sd.query_hostapis(info["hostapi"])["name"]


def input_devices() -> list[dict]:
    rows = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] <= 0:
            continue
        rows.append(
            {
                "index": i,
                "name": d["name"],
                "hostapi": sd.query_hostapis(d["hostapi"])["name"],
                "inputs": d["max_input_channels"],
                "default_sr": d["default_samplerate"],
                "low_latency_ms": d["default_low_input_latency"] * 1000,
            }
        )
    return rows


def resolve_input_device(spec: str | int | None) -> int:
    """Índice de dispositivo a partir de un índice, parte del nombre o None.

    None -> primer dispositivo de entrada ASIO. Con un nombre, se prefieren
    las coincidencias en el host API ASIO.
    """
    devs = input_devices()
    if not devs:
        raise RuntimeError("No hay dispositivos de entrada de audio.")
    if spec is None:
        asio = [d for d in devs if d["hostapi"] == "ASIO"]
        if not asio:
            raise RuntimeError(
                "No se encontró ningún dispositivo ASIO de entrada. "
                "¿Está instalado ASIO4ALL? Probá con --list-devices."
            )
        return asio[0]["index"]
    if isinstance(spec, int) or str(spec).isdigit():
        idx = int(spec)
        if not any(d["index"] == idx for d in devs):
            raise RuntimeError(f"El dispositivo {idx} no existe o no tiene entradas.")
        return idx
    needle = str(spec).lower()
    matches = [d for d in devs if needle in d["name"].lower()]
    if not matches:
        raise RuntimeError(f"Ningún dispositivo de entrada contiene '{spec}'.")
    matches.sort(key=lambda d: d["hostapi"] != "ASIO")
    return matches[0]["index"]


def format_device_table() -> str:
    lines = []
    lines.append(f"PortAudio: {sd.get_portaudio_version()[1]}")
    lines.append("Host APIs: " + ", ".join(h["name"] for h in sd.query_hostapis()))
    lines.append("")
    lines.append(f"{'':2}{'idx':>4}  {'host API':<20} {'ent':>3} {'SR':>7} {'lat ms':>7}  nombre")
    for d in input_devices():
        mark = "★" if d["hostapi"] == "ASIO" else " "
        lines.append(
            f"{mark:2}{d['index']:>4}  {d['hostapi']:<20} {d['inputs']:>3} "
            f"{d['default_sr']:>7.0f} {d['low_latency_ms']:>7.1f}  {d['name']}"
        )
    lines.append("")
    lines.append("★ = ASIO (recomendado). Usá --device con el índice o parte del nombre.")
    return "\n".join(lines)
