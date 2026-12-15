# Live Tap

**Un metrónomo que te sigue a vos, en lugar de que lo sigas vos a él.**
Live Tap escucha una guitarra eléctrica en tiempo real, detecta el tempo y el pulso mientras tocás y muestra `1 - 2 - 3 - 4` sincronizado con cada negra.

> **Estado:** en desarrollo. Iteración 1 de 5 terminada: el circuito completo funciona en vivo (captura → análisis → contador en pantalla) y está medido con casos sintéticos y grabaciones reales.

<p align="center">
  <img src="media/demo.gif" alt="Live Tap siguiendo una guitarra en vivo" width="640">
</p>
<p align="center"><a href="media/demo.mp4">Ver el video con sonido</a></p>

## Por qué existe

Soy guitarrista y desarrollador .NET. Quería practicar con un metrónomo que acompañe mi tempo real, y lo usé como excusa para meterme en un lenguaje y un dominio nuevos para mí: **Python y procesamiento de audio en tiempo real**.

## Qué tiene de interesante

- **Tiempo real con tres hilos:** uno captura el audio por ASIO, otro hace el análisis (DSP) y otro dibuja la pantalla, sin bloquearse entre sí.
- **Análisis de audio de punta a punta:** flujo espectral para detectar ataques, tempo por autocorrelación con peine armónico y un tracker de fase (PLL) con estados de enganche.
- **Medido, no a ojo:** 40 casos sintéticos con resultado conocido y grabaciones reales etiquetadas. En los sintéticos engancha en 2,5–4,4 s con F-measure 0,91–0,95 y un error de ±0,5 BPM, usando ~9 % de un núcleo en tiempo real.
- **Limitaciones documentadas:** qué casos todavía fallan, por qué y en qué iteración se atacan.

## Stack

Python 3.10 · sounddevice (PortAudio + ASIO) · NumPy / SciPy · pygame-ce · pytest

## Cómo se construyó

Lo desarrollé con **Claude Code** en un lenguaje y un dominio que no eran los míos. La IA aportó el conocimiento de DSP y el código; yo definí qué tenía que hacer, toqué la guitarra para las pruebas, etiqueté las grabaciones reales, revisé los resultados y decidí qué ajustar en cada iteración. El trabajo avanza por iteraciones con métricas, para que cada cambio se pueda comparar con el anterior.

## Plan

1. ✅ Circuito completo: captura → análisis → tempo → pulso → contador en pantalla.
2. Banco de pruebas con grabaciones reales y ajuste de parámetros.
3. Tracking robusto: octavas, síncopa y reenganche más rápido.
4. Detección automática del `1`.
5. Calibración de latencia y ejecutable para Windows.

## Documentación técnica

Instalación, uso, arquitectura detallada, pruebas y resultados: [docs/DESARROLLO.md](docs/DESARROLLO.md).

## Autor

**Rodolfo Sebastián Barrionuevo**, Senior Full Stack Developer (.NET / Angular) y músico.
[LinkedIn](https://www.linkedin.com/in/sebastian-barrionuevo)

---

© 2026 Rodolfo Sebastián Barrionuevo. Todos los derechos reservados.
El código se publica solo para consulta. No se permite copiarlo, modificarlo, distribuirlo ni usarlo, total o parcialmente, sin autorización escrita del autor.
