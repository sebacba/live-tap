# Live Tap

Metrónomo visual en tiempo real que sigue el pulso de una guitarra eléctrica.
Captura audio en vivo vía ASIO (ASIO4ALL), estima tempo y fase de forma adaptativa
y muestra `1 - 2 - 3 - 4` sincronizado con cada negra (compás de 4/4).

## Entorno objetivo

- Windows 11, Python 3.10 (venv propio del proyecto, versiones fijadas)
- Placa: Behringer UMC204HD + driver ASIO4ALL v2 (48 kHz, buffer 256)
- Pantalla 1366×768 @ 60 Hz

## Arquitectura (resumen)

- **Hilo de audio** (callback PortAudio/ASIO): solo copia bloques a un ring buffer.
- **Hilo DSP**: flujo espectral (ODF) → picos → tempo por autocorrelación con peine
  armónico → tracker de fase (PLL) → snapshot de estado.
- **Hilo UI** (pygame-ce): dibuja el beat *predicho*, compensando latencia.
- Fuente de audio intercambiable: ASIO en vivo o archivo WAV (reproducible).

## Estructura

```
livetap/
  audio/   captura ASIO, lectura de archivos, ring buffer
  dsp/     ODF, tempo, tracker, downbeat
  ui/      display principal y tira de debug
tools/     utilidades (listar dispositivos, evaluación, patrones sintéticos)
tests/
```

## Plan de iteraciones

1. Vertical slice: captura → ODF → tempo → PLL → contador en pantalla.
2. Banco de pruebas offline con métricas (mir_eval).
3. Tracking robusto: reenganche, errores de octava, silencios.
4. Detección automática del `1`.
5. Calibración de latencia y ejecutable (PyInstaller).
