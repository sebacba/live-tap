"""Octava por compás, corrección de octava, tramos nuevos y ruido inicial."""
import numpy as np
import pytest

from livetap.dsp.peaks import Onset
from livetap.dsp.tempo import TempoEstimate
from livetap.dsp.tracker import BeatTracker, TrackerParams, TrackerState
from livetap.engine import EngineConfig, Processor, run_offline
from livetap.evaluation import evaluate
from livetap.synth import bars_for, generate

FR = 48000 / 256


def _truth(res):
    return {"beats": res.beats, "numbers": res.numbers, "segments": res.segments}


@pytest.mark.parametrize("bpm", [105, 160])
def test_ncncn_pattern_counts_quarters_not_strokes(bpm):
    """negra-corchea-negra-corchea-negra con golpes parejos: no marcar el doble."""
    res = generate("ncncn", [(bpm, bars_for(bpm, 20))], seed=bpm + 2)
    rep, _ = evaluate(res.audio, res.samplerate, _truth(res), EngineConfig())
    assert rep.lock_s is not None and rep.lock_s < 5.0, rep
    assert abs(rep.bpm_est[0] / bpm - 1) < 0.03, rep


def test_new_segment_starts_from_scratch():
    """Tras 6 s de silencio, el tramo nuevo engancha a su propio tempo."""
    res = generate("ncncn", [(160, bars_for(160, 12)), (60, 1, "pausa"), (105, bars_for(105, 12))], seed=11)
    rep, _ = evaluate(res.audio, res.samplerate, _truth(res), EngineConfig())
    assert rep.relock_s[1] is not None and rep.relock_s[1] < 5.0, rep
    assert abs(rep.bpm_est[1] / 105 - 1) < 0.03, rep


def test_no_lock_on_noise_after_calibration():
    """Ruido de fondo que sube un poco tras la calibración no debe enganchar."""
    rng = np.random.default_rng(0)
    sr = 48000
    quiet = rng.normal(0, 10 ** (-78 / 20), 2 * sr)  # calibración
    # después: ruido más alto (mano sobre las cuerdas) con chasquidos débiles
    louder = rng.normal(0, 10 ** (-70 / 20), 6 * sr)
    for t in np.arange(0.1, 6, 0.3):
        i = int(t * sr)
        louder[i : i + 200] += rng.normal(0, 10 ** (-62 / 20), 200)
    x = np.concatenate([quiet, louder]).astype(np.float32)
    out = run_offline(x, sr, EngineConfig(calibrate_s=2.0))
    assert out.first_lock_t is None, out.state_trace


def _feed(tr, t0, t1, period, tempo, octave=None, step=1 / FR):
    """Onsets en cada negra de ``period``; el estimador devuelve ``tempo``.
    ``octave``: puntajes {multiplicador: puntaje} entregados cada 0,25 s."""
    nxt = t0
    t = t0
    k = 0
    while t < t1:
        ons = []
        if t >= nxt:
            ons.append(Onset(nxt, 1.0))
            nxt += period
        tr.update(t, ons, tempo, np.zeros(int(4 * FR)))
        if octave is not None and k % 47 == 0:
            tr.octave_update(t, octave, np.zeros(int(4 * FR)))
        t += step
        k += 1


def test_tracker_corrects_octave_when_sustained():
    tr = BeatTracker(FR, TrackerParams())
    T = 60 / 105
    est = TempoEstimate(210.0, 60 / 210, 0.6)
    _feed(tr, 0.0, 3.0, T, est)
    assert tr.state == TrackerState.LOCKED and abs(tr.period - 60 / 210) < 0.01
    # la mitad del tempo (multiplicador 0,5) explica mejor la repetición del compás
    _feed(tr, 3.0, 3.0 + tr.p.octave_window_s + 0.5, T, est, octave={1.0: 0.4, 0.5: 0.6, 2.0: -0.5})
    assert abs(tr.period / T - 1) < 0.03
    # y no vuelve atrás enseguida aunque la evidencia se invierta (enfriamiento)
    _feed(tr, 5.6, 5.6 + tr.p.octave_window_s + 0.5, T, est, octave={1.0: 0.4, 2.0: 0.6, 0.5: -0.5})
    assert abs(tr.period / T - 1) < 0.03


def test_tracker_ignores_weak_octave_evidence():
    tr = BeatTracker(FR, TrackerParams())
    T = 60 / 105
    est = TempoEstimate(210.0, 60 / 210, 0.6)
    _feed(tr, 0.0, 3.0, T, est)
    _feed(tr, 3.0, 8.0, T, est, octave={1.0: 0.50, 0.5: 0.52, 2.0: -0.5})
    assert abs(tr.period - 60 / 210) < 0.01


def test_tracker_needs_several_onsets_to_acquire():
    tr = BeatTracker(FR, TrackerParams())
    est = TempoEstimate(120.0, 0.5, 0.9)
    # dos ataques sueltos: no alcanza
    tr.update(1.0, [Onset(1.0, 1.0)], est, np.zeros(400))
    tr.update(1.5, [Onset(1.5, 1.0)], est, np.zeros(400))
    assert tr.state == TrackerState.ACQUIRING
    for k in range(2, 5):
        tr.update(1.0 + 0.5 * k, [Onset(1.0 + 0.5 * k, 1.0)], est, np.zeros(400))
    assert tr.state == TrackerState.LOCKED


def test_processor_resets_tracker_after_silence():
    sr = 48000
    a = generate("negras", [(150, 8)], seed=1, tail_s=0.0)
    b = generate("negras", [(100, 8)], seed=2, lead_in_s=0.0)
    gap = np.random.default_rng(0).normal(0, 10 ** (-65 / 20), 5 * sr).astype(np.float32)
    x = np.concatenate([a.audio, gap, b.audio])
    proc = Processor(sr, EngineConfig())
    for s in range(0, len(x) - len(x) % 256, 256):
        proc.process_hop(x[s : s + 256])
    assert proc.new_segments >= 2  # primer ataque + tramo nuevo
    assert proc.tracker.period is not None and abs(60 / proc.tracker.period / 100 - 1) < 0.03
