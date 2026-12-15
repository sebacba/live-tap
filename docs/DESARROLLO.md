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

Panel de pruebas (derecha): un **cronómetro** del tramo actual (arranca con el
primer ataque, se pone verde a los 30 s) y la **lista de tramos** con duración y
BPM promedio. Un tramo termina tras 1,5 s sin ataques. Al salir, la lista se
imprime y, si se grabó, se guarda junto al WAV como `*.tramos.txt`.

## Arquitectura

- **Hilo de audio** (callback PortAudio/ASIO): copia el bloque al ring buffer y nada más.
- **Hilo DSP** (`livetap/engine.py`): pasa-altos 70 Hz → compuerta de ruido calibrable
  (ruido + 12 dB) → flujo espectral (Hann 1024 / hop 256 = 5,3 ms) → picking (mediana móvil,
  60 ms mínimo; sólo cuentan ataques ≥ 6 dB sobre la compuerta) → tempo por autocorrelación
  de 8 s (ODF suavizada con σ 20 ms) con peine armónico (T, 2T, 4T) → **elección de la negra
  por compás**: entre T/2, T y 2T de los mejores picos gana el que hace que 4T (el compás)
  coincida con la repetición del patrón, penalizando los "beats vacíos" (sin ataque propio) y
  con sesgo suave hacia 135 BPM → tracker PLL (ventana ±0,2·T, α 0,3, β 0,05) con estados
  `ACQUIRING / LOCKED / HOLD` → publica un `Snapshot` inmutable.
- **Enganche**: exige ≥ 4 ataques reales en ~2 s (3,5 períodos en tempos lentos) y el mismo
  tempo durante 0,5 s, así el ruido inicial no engancha.
- **Corrección de octava**: ya enganchado, si durante 2 s el puntaje de compás favorece
  sostenidamente x2 o /2 (ventaja ≥ 8 %), el tracker se re-engancha a esa octava; después
  hay 6 s de enfriamiento. Bajar a la mitad se bloquea si los beats intermedios tienen
  ataques propios.
- **Tramo nuevo = búsqueda nueva**: tras ≥ 1,5 s (o 4 beats) sin ataques, el próximo ataque
  reinicia tracker y estimador sin arrastrar el período anterior (mismo criterio que la
  lista de tramos).
- **Hilo UI** (`livetap/ui/display.py`, pygame-ce): no espera a "detectar" el beat; proyecta
  el beat *predicho* al instante actual del reloj de audio + adelanto configurable.
- **Reloj maestro**: el índice absoluto de muestra. Archivo y vivo usan la misma interfaz
  (`AudioSource`), y `run_offline` ejecuta exactamente el mismo código que el vivo.

```
livetap/
  audio/        ring buffer, AsioInput, FileInput, WavRecorder, dispositivos
  dsp/          odf.py, peaks.py, tempo.py, tracker.py (módulos puros, testeables)
  engine.py     Processor (pipeline) + Engine (hilo) + run_offline
  synth.py      patrones sintéticos tipo guitarra con ground truth
  evaluation.py F-measure ±70 ms, tiempo de enganche, BPM
  ui/           ventana pygame
tools/          list_devices.py, synth_patterns.py, evaluate.py, eval_real.py (+ real_labels.json)
tests/          pytest
```

## Pruebas y evaluación

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools\synth_patterns.py      # genera data\synth (40 casos)
.\.venv\Scripts\python.exe tools\evaluate.py            # tabla de métricas
.\.venv\Scripts\python.exe tools\evaluate.py recordings # tus grabaciones, si tienen .json
.\.venv\Scripts\python.exe tools\eval_real.py -v        # grabaciones reales etiquetadas
```

`tools\real_labels.json` marca, por grabación de `recordings\`, los tramos con su BPM real
(`✔` = confirmado). `eval_real.py` informa por tramo la mediana de BPM del tracker, si está en
la octava correcta y el tiempo hasta un enganche correcto (sostenido 2 s), y avisa si engancha
durante el silencio inicial. Sale con código 1 si algún tramo confirmado falla.

Los sintéticos incluyen `ncncn_*` (negra-corchea-negra-corchea-negra, golpes parejos, de 90 a
175 BPM) y `tramos_160_105` (dos tramos separados por una pausa).

Tracking de tempo (Iteración 1b) en las grabaciones reales: los tres tramos confirmados
(≈160, ≈104 y ≈155 BPM) quedan en la octava correcta y enganchan en 2,8–3,9 s, sin enganche
en silencio. En los sintéticos: F media 0,727 (40 casos), enganche mediana 3,5 s.

Resultados de la Iteración 1 sobre los sintéticos (guitarra Karplus-Strong, jitter ±5 ms):

- Negras, corcheas (70–180 BPM salvo corcheas a 80), silencios y distorsión:
  engancha en 2,5–4,4 s, F-measure 0,91–0,95 (0,97–0,98 desde el enganche), BPM ±0,5.
- Cambio de tempo (90→130, 140→100, 80→120): reengancha en 4,1–5,4 s.
- CPU del hilo DSP: ~4 % de un núcleo offline, ~9 % en tiempo real, ~14 % con la UI corriendo.

### Limitaciones conocidas (para la Iteración 3)

- **Octava**: corcheas parejas a 70–90 BPM son idénticas a negras a 140–180 (misma tasa,
  ningún acento); con el sesgo en 135 se leen al doble. Si tocás patrones lentos en corcheas
  usá `--bias-bpm 100` (pero entonces rasgueos fuertes a ~160 tardan más en enganchar) o
  acotá `--bpm-max`.
- **Síncopa fuerte** (la mitad de los ataques a contratiempo y sin ataque en el 3): engancha
  la fase al contratiempo. Falla en 6 de los 7 tempos del caso sintético `sincopa`.
- El enganche pide 0,5 s de tempo estable y una ventana de 8 s: engancha en ~3,5 s (antes
  ~2,7 s) y tras un cambio brusco de tempo sin pausa reengancha en ~5,5–6,5 s.
- El "1" es cíclico: arranca en el primer beat enganchado y se corrige con `ESPACIO`.

## Plan de iteraciones

1. ✅ Vertical slice: captura → ODF → tempo → PLL → contador en pantalla.
2. Banco de pruebas con grabaciones reales y ajuste de parámetros.
3. Tracking robusto: octavas, síncopa, reenganche más rápido.
4. Detección automática del `1`.
5. Calibración de latencia y ejecutable (PyInstaller).

---

© 2026 Rodolfo Sebastián Barrionuevo. Todos los derechos reservados.
El código se publica solo para consulta. No se permite copiarlo, modificarlo, distribuirlo ni usarlo, total o parcialmente, sin autorización escrita del autor.
