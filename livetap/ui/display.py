"""Ventana pygame: número 1-2-3-4 grande, estado y tira de depuración.

La UI no espera a que el DSP "detecte" el beat: proyecta el beat *predicho*
(snapshot del tracker) al instante actual del reloj de audio más un
adelanto configurable (latencia de pantalla + ajuste manual).
"""
from __future__ import annotations

import time

import pygame

from ..engine import Engine, Snapshot

W, H = 1280, 700  # entra en 1366x768 con barra de tareas

BG = (16, 17, 22)
FG = (232, 234, 240)
MUTED = (120, 124, 138)
ONE = (255, 140, 50)  # el "1"
BEAT = (110, 170, 255)
OK = (90, 200, 120)
WARN = (240, 190, 70)
BAD = (230, 90, 80)

STATE_TEXT = {
    "CALIBRATING": ("CALIBRANDO · no toques", WARN),
    "ACQUIRING": ("BUSCANDO PULSO", WARN),
    "LOCKED": ("ENGANCHADO", OK),
    "HOLD": ("SIN ATAQUES · inercia", WARN),
}

FLASH_S = 0.12
STATUS_H = 112  # barra inferior fija
DEBUG_H = 200  # tira de depuración (encima de la barra)
PANEL_X = 1010  # panel derecho: cronómetro del tramo y lista de tramos
TARGET_S = 30.0  # duración objetivo de cada tramo de prueba


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("segoeui", "arial", "dejavusans"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _mono(size: int) -> pygame.font.Font:
    """Fuente monoespaciada para que las columnas de la lista queden alineadas."""
    for name in ("consolas", "couriernew", "dejavusansmono"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _mix(a, b, k: float):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


class Display:
    def __init__(self, engine: Engine, latency_offset_ms: float = 20.0, title: str = "Live Tap"):
        self.engine = engine
        self.source = engine.source
        self.offset_s = latency_offset_ms / 1000.0
        self.show_debug = False
        self.fullscreen = False
        self.title = title

    # ------------------------------------------------------------------
    def _now(self) -> float:
        """Tiempo (reloj de audio) que corresponde a lo que se ve en pantalla."""
        return self.source.now_samples() / self.source.samplerate + self.offset_s

    def run(self) -> None:
        pygame.init()
        pygame.display.set_caption(self.title)
        try:
            self.screen = pygame.display.set_mode((W, H), pygame.SCALED, vsync=1)
        except pygame.error:
            self.screen = pygame.display.set_mode((W, H))
        self.f_big = _font(400, bold=True)
        self.f_mid = _font(40, bold=True)
        self.f_small = _font(22)
        self.f_tiny = _font(16)
        self.f_timer = _font(54, bold=True)
        self.f_row = _mono(22)
        clock = pygame.time.Clock()
        self.engine.start()
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    running = self._on_key(ev.key)
            if self.engine.finished and self.engine.error is None and not self.source.is_live:
                # el archivo terminó: dejar la última imagen 1 s y salir
                self._draw(self.engine.snapshot)
                pygame.display.flip()
                time.sleep(1.0)
                running = False
                continue
            self._draw(self.engine.snapshot)
            pygame.display.flip()
            clock.tick(120)
        self.engine.stop()
        self.engine.join(timeout=2.0)
        pygame.quit()

    def _on_key(self, key) -> bool:
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            self.engine.request_resync(self._now())
        elif key == pygame.K_d:
            self.show_debug = not self.show_debug
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.offset_s += 0.005
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.offset_s -= 0.005
        elif key == pygame.K_f:
            pygame.display.toggle_fullscreen()
        return True

    # ------------------------------------------------------------------
    def _draw(self, s: Snapshot) -> None:
        scr = self.screen
        now = self._now()
        proj = s.number_at(now) if s.state in ("LOCKED", "HOLD") else None

        bg = BG
        if proj is not None:
            number, since = proj
            if since < FLASH_S and not s.dim:
                k = (1 - since / FLASH_S) * (0.35 if number == 1 else 0.18)
                bg = _mix(BG, ONE if number == 1 else BEAT, k)
        scr.fill(bg)

        status_top = H - STATUS_H
        big_area_h = status_top - (DEBUG_H if self.show_debug else 0)
        cy = big_area_h // 2 + 20

        if proj is not None:
            number, since = proj
            color = ONE if number == 1 else FG
            if s.dim or s.state == "HOLD":
                color = _mix(BG, color, 0.35 if s.dim else 0.7)
            txt = self.f_big.render(str(number), True, color)
            scr.blit(txt, txt.get_rect(center=(W // 2, cy)))
            # 4 puntos de posición en el compás
            for i in range(4):
                x = W // 2 + (i - 1.5) * 60
                c = (ONE if i == 0 else BEAT) if i + 1 == number else (50, 52, 62)
                pygame.draw.circle(scr, c, (int(x), 40), 12)
        else:
            txt = self.f_big.render("·", True, (60, 62, 72))
            scr.blit(txt, txt.get_rect(center=(W // 2, cy)))

        self._draw_segments(s, now, bottom=big_area_h)
        self._draw_status(s, status_top)
        if self.show_debug:
            self._draw_debug(s, now, top=big_area_h, height=DEBUG_H - 6)
        if self.engine.error is not None:
            msg = self.f_small.render(f"Error de audio: {self.engine.error}", True, BAD)
            scr.blit(msg, (20, 70))

    def _draw_segments(self, s: Snapshot, now: float, bottom: int) -> None:
        """Cronómetro del tramo en curso y lista de tramos terminados."""
        scr = self.screen
        x, w = PANEL_X, W - PANEL_X - 20
        y = 70
        scr.blit(self.f_tiny.render("TRAMO ACTUAL", True, MUTED), (x, y))
        y += 20
        if s.seg_start is not None:
            el = max(0.0, now - s.seg_start)
            col = OK if el >= TARGET_S else FG
            scr.blit(self.f_timer.render(f"{el:4.0f} s", True, col), (x, y))
            frac = min(1.0, el / TARGET_S)
        else:
            scr.blit(self.f_timer.render("  — s", True, (70, 73, 85)), (x, y))
            frac = 0.0
        y += 62
        pygame.draw.rect(scr, (45, 47, 58), (x, y, w, 8), border_radius=4)
        if frac > 0:
            pygame.draw.rect(scr, OK if frac >= 1 else BEAT, (x, y, int(w * frac), 8), border_radius=4)
        scr.blit(self.f_tiny.render(f"objetivo {TARGET_S:.0f} s", True, MUTED), (x, y + 12))
        y += 44
        scr.blit(self.f_tiny.render("TRAMOS  ·  duración  ·  BPM promedio", True, MUTED), (x, y))
        y += 24
        row_h = 30
        max_rows = max(0, (bottom - y - 8) // row_h)
        segs = s.segments
        shown = segs[-max_rows:] if max_rows else ()
        first_idx = len(segs) - len(shown) + 1
        if not segs:
            scr.blit(self.f_small.render("(todavía ninguno)", True, (80, 84, 96)), (x, y))
        for i, seg in enumerate(shown):
            n = first_idx + i
            bpm = f"{seg.bpm:5.1f}" if seg.bpm is not None else "   — "
            txt = f"#{n:<2} {seg.duration:4.0f} s  {bpm}"
            col = FG if i == len(shown) - 1 else MUTED
            scr.blit(self.f_row.render(txt, True, col), (x, y + i * row_h))

    def _draw_status(self, s: Snapshot, y0: int) -> None:
        scr = self.screen
        label, col = STATE_TEXT.get(s.state, (s.state, FG))
        pygame.draw.rect(scr, (12, 13, 17), (0, y0, W, H - y0))
        y = y0 + 6
        bpm = f"{s.bpm:5.1f}" if s.bpm else "  —  "
        scr.blit(self.f_mid.render(f"{bpm} BPM", True, FG), (24, y))
        scr.blit(self.f_mid.render(label, True, col), (300, y))
        # barra de confianza
        bx, by, bw, bh = 760, y + 14, 160, 16
        pygame.draw.rect(scr, (45, 47, 58), (bx, by, bw, bh), border_radius=4)
        pygame.draw.rect(scr, OK if s.tempo_confidence > 0.4 else WARN,
                         (bx, by, int(bw * max(0.0, min(1.0, s.tempo_confidence))), bh), border_radius=4)
        scr.blit(self.f_tiny.render("confianza", True, MUTED), (bx, by + 18))
        lvl = f"nivel {s.level_dbfs:5.1f} dBFS · compuerta {s.gate_dbfs:5.1f}"
        info = (f"adelanto {self.offset_s * 1000:+.0f} ms · DSP {100 * s.dsp_load:4.1f} % · "
                f"pérdidas {s.overflows} · {lvl}")
        scr.blit(self.f_tiny.render(info, True, MUTED), (24, y + 58))
        keys = "ESPACIO: este es el 1 · D: depuración · +/-: adelanto · F: pantalla completa · ESC: salir"
        scr.blit(self.f_tiny.render(keys, True, MUTED), (24, y + 80))
        scr.blit(self.f_tiny.render(self.source.description, True, (80, 84, 96)), (24, 8))

    def _draw_debug(self, s: Snapshot, now: float, top: int, height: int) -> None:
        scr = self.screen
        pygame.draw.rect(scr, (24, 25, 32), (0, top, W, height))
        if s.odf_times is None or len(s.odf_times) < 2:
            return
        t_right = max(now, s.t_engine) + 0.6
        t_left = t_right - 5.0
        sx = lambda t: int((t - t_left) / (t_right - t_left) * W)  # noqa: E731
        vals = s.odf_values
        vmax = max(1e-9, float(vals.max()))
        pts = [(sx(t), top + height - 10 - int(v / vmax * (height - 30)))
               for t, v in zip(s.odf_times, vals) if t >= t_left]
        if len(pts) > 1:
            pygame.draw.lines(scr, (120, 130, 160), False, pts, 1)
        for t in s.onsets:
            if t >= t_left:
                pygame.draw.line(scr, WARN, (sx(t), top + height - 20), (sx(t), top + height - 2), 2)
        for t, n in s.beats:
            if t >= t_left:
                c = ONE if n == 1 else OK
                pygame.draw.line(scr, c, (sx(t), top + 4), (sx(t), top + 26), 3)
                scr.blit(self.f_tiny.render(str(n), True, c), (sx(t) + 4, top + 4))
        # beats futuros predichos
        if s.next_beat is not None and s.period:
            t = s.next_beat
            while t < t_right:
                if t > t_left:
                    pygame.draw.line(scr, MUTED, (sx(t), top + 4), (sx(t), top + 18), 1)
                t += s.period
        pygame.draw.line(scr, (200, 200, 210), (sx(s.t_engine), top), (sx(s.t_engine), top + height), 1)
        pygame.draw.line(scr, ONE, (sx(now), top), (sx(now), top + height), 1)
        legend = "ODF · onsets (amarillo) · beats emitidos · beats predichos (gris) · DSP (blanco) · pantalla (naranja)"
        scr.blit(self.f_tiny.render(legend, True, MUTED), (8, top + 30))
