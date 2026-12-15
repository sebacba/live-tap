"""Pruebas de punta a punta sobre patrones sintéticos con ground truth."""
import numpy as np
import pytest

from livetap.engine import EngineConfig
from livetap.evaluation import evaluate, f_measure, lock_time
from livetap.synth import bars_for, generate


def _truth(res):
    return {"beats": res.beats, "numbers": res.numbers, "segments": res.segments}


@pytest.mark.parametrize(
    "pattern,bpm",
    [("negras", 80), ("negras", 120), ("corcheas", 100), ("corcheas", 140), ("silencios", 120), ("negras", 160)],
)
def test_constant_tempo_locks_fast_and_tracks(pattern, bpm):
    res = generate(pattern, [(bpm, bars_for(bpm, 20))], seed=bpm)
    rep, _ = evaluate(res.audio, res.samplerate, _truth(res), EngineConfig())
    assert rep.lock_s is not None and rep.lock_s < 5.0, rep
    assert rep.f_after_lock > 0.9, rep
    assert abs(rep.bpm_est[0] - bpm) / bpm < 0.02, rep


def test_distorted_guitar():
    res = generate("corcheas", [(110, bars_for(110, 20))], seed=3, distortion=8.0)
    rep, _ = evaluate(res.audio, res.samplerate, _truth(res), EngineConfig())
    assert rep.lock_s is not None and rep.lock_s < 5.0 and rep.f_after_lock > 0.9, rep


def test_tempo_change_relocks():
    res = generate("corcheas", [(90, bars_for(90, 15)), (130, bars_for(130, 15))], seed=7)
    rep, _ = evaluate(res.audio, res.samplerate, _truth(res), EngineConfig())
    # La ventana de tempo es de 8 s (antes 6) para poder ver la repetición del
    # compás (4T), así que el reenganche tras un cambio brusco tarda algo más.
    assert rep.relock_s[1] is not None and rep.relock_s[1] < 7.0, rep
    assert abs(rep.bpm_est[1] - 130) < 2.0, rep


def test_level_independence():
    """El mismo patrón a -30 dBFS y a -3 dBFS da los mismos beats."""
    a = generate("negras", [(120, 10)], seed=1, level_dbfs=-30, noise_dbfs=-90)
    b = generate("negras", [(120, 10)], seed=1, level_dbfs=-3, noise_dbfs=-90)
    ra, _ = evaluate(a.audio, a.samplerate, _truth(a), EngineConfig())
    rb, _ = evaluate(b.audio, b.samplerate, _truth(b), EngineConfig())
    assert ra.f_after_lock > 0.9 and rb.f_after_lock > 0.9
    assert abs(ra.mean_offset_ms - rb.mean_offset_ms) < 5


def test_metrics_helpers():
    ref = np.arange(0, 10, 0.5)
    assert f_measure(ref + 0.03, ref)[0] == 1.0
    assert f_measure(ref + 0.25, ref)[0] == 0.0
    est = np.concatenate([ref[:4] + 0.2, ref[4:]])
    assert lock_time(est, ref) == pytest.approx(2.0)
