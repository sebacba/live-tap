# Live Tap

Metrónomo visual en tiempo real que sigue el pulso de una guitarra eléctrica.
Captura audio en vivo vía ASIO (ASIO4ALL), estima tempo y fase de forma adaptativa
y muestra `1 - 2 - 3 - 4` sincronizado con cada negra (compás de 4/4).

## Entorno objetivo

- Windows 11, Python 3.10 (`C:\Python310`) en un venv propio del proyecto, versiones fijadas
- Placa: Behringer UMC204HD + driver ASIO4ALL v2 (48 kHz, buffer 256)
- Pantalla 1366×768 @ 60 Hz (la ventana mide 1280×700)

## Instalación

```powershell
C:\Python310\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ASIO: el wheel de `sounddevice` trae un PortAudio con ASIO que solo se carga si
`SD_ENABLE_ASIO=1` está definido antes del import. El proyecto lo hace solo
(`livetap/audio/devices.py`), no hay que configurar nada.

## Uso

```powershell
# dispositivos de entrada (★ = ASIO) y prueba de captura de 3 s
.\.venv\Scripts\python.exe tools\list_devices.py --probe --channel 1 --seconds 3

# en vivo: primer dispositivo ASIO, canal 1, grabando la sesión en recordings\
.\.venv\Scripts\python.exe -m livetap --channel 1 --record

# desde un archivo (lo reproduce mientras lo analiza)
.\.venv\Scripts\python.exe -m livetap --file data\synth\corcheas_120.wav --play
```

Opciones principales de `python -m livetap`:

| Opción | Para qué |
|---|---|
| `--list-devices` | listar entradas y salir |
| `--device X` | índice o parte del nombre (por defecto el primer ASIO) |
| `--channel N` | entrada de la placa, desde 1 |
| `--blocksize 256` | buffer ASIO; subir a 512 si hay "pérdidas" |
| `--record [RUTA]` | grabar la sesión en vivo a WAV (PCM 24) |
| `--file WAV [--play]` | analizar un archivo en tiempo real |
| `--latency-offset-ms 20` | adelanto de la pantalla (se ajusta con `+`/`-`) |
| `--calibrate-s 2` | segundos midiendo ruido al inicio (en vivo: no tocar) |
| `--bpm-min/--bpm-max/--bias-bpm` | rango de tempo y tempo "típico" (ver octavas abajo) |
| `--two-band` | ODF de dos bandas (más peso al palm mute) |

Teclas: `ESPACIO` marca el beat actual como "1" · `D` tira de depuración ·
`+`/`-` adelanto ±5 ms · `F` pantalla completa · `ESC` salir.

## Arquitectura

- **Hilo de audio** (callback PortAudio/ASIO): copia el bloque al ring buffer y nada más.
- **Hilo DSP** (`livetap/engine.py`): pasa-altos 70 Hz → compuerta de ruido calibrable →
  flujo espectral (Hann 1024 / hop 256 = 5,3 ms) → picking (mediana móvil, 60 ms mínimo) →
  tempo por autocorrelación de 6 s con peine armónico (T, 2T, 4T) y sesgo hacia 120 BPM →
  tracker PLL (ventana ±0,2·T, α 0,3, β 0,05) con estados `ACQUIRING / LOCKED / HOLD` →
  publica un `Snapshot` inmutable.
- **Hilo UI** (`livetap/ui/display.py`, pygame-ce): no espera a "detectar" el beat; proyecta
  el beat *predicho* al instante actual del reloj de audio + adelanto configurable.
- **Reloj maestro**: el índice absoluto de muestra. Archivo y vivo usan la misma interfaz
  (`AudioSource`), y `run_offline` ejecuta exactamente el mismo código que el vivo.

```
livetap/
  audio/      ring buffer, AsioInput, FileInput, WavRecorder, dispositivos
  dsp/        odf.py, peaks.py, tempo.py, tracker.py (módulos puros, testeables)
  engine.py   Processor (pipeline) + Engine (hilo) + run_offline
  synth.py    patrones sintéticos tipo guitarra con ground truth
  evaluation.py  F-measure ±70 ms, tiempo de enganche, BPM
  ui/         ventana pygame
tools/        list_devices.py, synth_patterns.py, evaluate.py
tests/        pytest
```

## Pruebas y evaluación

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools\synth_patterns.py      # genera data\synth (33 casos)
.\.venv\Scripts\python.exe tools\evaluate.py            # tabla de métricas
.\.venv\Scripts\python.exe tools\evaluate.py recordings # tus grabaciones, si tienen .json
```

Resultados de la Iteración 1 sobre los sintéticos (guitarra Karplus-Strong, jitter ±5 ms):

- Negras, corcheas (70–180 BPM salvo corcheas a 80), silencios y distorsión:
  engancha en 2,5–4,4 s, F-measure 0,91–0,95 (0,97–0,98 desde el enganche), BPM ±0,5.
- Cambio de tempo (90→130, 140→100, 80→120): reengancha en 4,1–5,4 s.
- CPU del hilo DSP: ~4 % de un núcleo offline, ~9 % en tiempo real, ~14 % con la UI corriendo.

### Limitaciones conocidas (para la Iteración 3)

- **Octava**: corcheas a 80 BPM y negras a 160 BPM tienen la misma tasa de ataques; con el
  sesgo en 120 se leen como 160. Si tocás patrones lentos en corcheas usá
  `--bias-bpm 90` (pero entonces negras a 160 se leen como 80) o acotá `--bpm-max`.
- **Síncopa fuerte** (la mitad de los ataques a contratiempo y sin ataque en el 3): engancha
  la fase al contratiempo. Falla en los 7 tempos del caso sintético `sincopa`.
- El "1" es cíclico: arranca en el primer beat enganchado y se corrige con `ESPACIO`.

## Plan de iteraciones

1. ✅ Vertical slice: captura → ODF → tempo → PLL → contador en pantalla.
2. Banco de pruebas con grabaciones reales y ajuste de parámetros.
3. Tracking robusto: octavas, síncopa, reenganche más rápido.
4. Detección automática del `1`.
5. Calibración de latencia y ejecutable (PyInstaller).
