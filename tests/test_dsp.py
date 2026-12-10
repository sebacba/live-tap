import math

import numpy as np

from livetap.dsp.odf import NoiseGate, SpectralFluxODF
from livetap.dsp.peaks import OnsetPicker
from livetap.dsp.tempo import TempoEstimator
from livetap.dsp.tracker import BeatTracker, TrackerState
from livetap.engine import EngineConfig, Processor, Snapshot

SR = 48000
HOP = 256
FR = SR / HOP


def clicks(times, dur, sr=SR):
    """Ráfagas de ruido decrecientes (ataques nítidos)."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-4, int(dur * sr)).astype(np.float32)
    n = int(0.05 * sr)
    burst = rng.uniform(-1, 1, n) * np.exp(-np.arange(n) / (0.01 * sr))
    for t in times:
        i = int(t * sr)
        x[i : i + n] += 0.3 * burst[: len(x[i : i + n])]
    return x


def test_odf_and_picker_find_clicks():
    times = [0.5 + 0.4 * k for k in range(8)]
    x = clicks(times, 4.0)
    p = Processor(SR, EngineConfig())
    found = []
    for s in range(0, len(x) - HOP, HOP):
        o, _ = p.process_hop(x[s : s + HOP])
        if o is not None:
            found.append(o.t)
    found = [t for t in found if t > 0.3]
    assert len(found) == len(times)
    err = np.array(found) - np.array(times)
    assert np.all(np.abs(err) < 0.02), err


def test_gate_calibration_sets_threshold_above_noise():
    g = NoiseGate(floor_dbfs=-90, margin_db=10)
    g.begin_calibration()
    for _ in range(100):
        g.feed_calibration(1e-3)  # -60 dBFS
    g.end_calibration()
    assert math.isclose(g.threshold_dbfs, -50, abs_tol=0.1)
    assert not g.is_open(1e-3) and g.is_open(1e-2)


def test_odf_is_zero_on_steady_signal():
    odf = SpectralFluxODF(SR)
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    vals = [odf.process(x[s : s + HOP])[0] for s in range(0, len(x) - HOP, HOP)]
    assert max(vals[8:]) < 0.05 * max(vals[:5] + [1e-9])


def test_tempo_estimator_on_pulse_train():
    for bpm in (70, 100, 128, 160):
        te = TempoEstimator(FR)
        period_frames = 60 * FR / bpm
        for n in range(int(8 * FR)):
            phase = (n % period_frames)
            te.push(1.0 if phase < 1 else 0.0)
        est = te.estimate()
        assert est is not None
        assert abs(est.bpm - bpm) / bpm < 0.02, (bpm, est)
        assert est.confidence > 0.5


def test_picker_min_gap():
    pk = OnsetPicker(FR, min_gap_s=0.06)
    # picos en las tramas 2, 4 (a 10,7 ms: se descarta) y 20 (a 96 ms: vale)
    seq = [0, 0, 5, 0, 6] + [0] * 15 + [7, 0]
    hits = [pk.process(v, i / FR) for i, v in enumerate(seq)]
    times = [h.t for h in hits if h]
    assert len(times) == 2  # el pico a 10 ms del primero se descarta


def test_tracker_resync_and_numbers():
    tr = BeatTracker(FR)
    tr.state = TrackerState.LOCKED
    tr.period = 0.5
    tr.next_beat = 10.0
    tr.next_count = 7
    assert tr.number_of(7) == 4  # (7 - 0) % 4 + 1
    tr.resync(10.04)  # el beat más cercano (10.0, cuenta 7) pasa a ser el 1
    assert tr.number_of(7) == 1 and tr.number_of(8) == 2


def test_snapshot_projects_number_to_display_time():
    s = Snapshot(t_engine=9.9, state="LOCKED", period=0.5, next_beat=10.0, next_count=4, downbeat_offset=4,
                 bpm=120, tempo_confidence=0.9, dim=False, level_dbfs=-20, gate_dbfs=-70, dsp_load=0, overflows=0)
    assert s.number_at(10.01)[0] == 1
    assert s.number_at(10.6)[0] == 2
    assert s.number_at(9.8)[0] == 4  # el beat anterior
    n, since = s.number_at(11.55)
    assert n == 4 and abs(since - 0.05) < 1e-9
