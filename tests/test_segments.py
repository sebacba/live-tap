from livetap.segments import SegmentLog

FR = 0.01  # paso de "trama" para las pruebas


def feed(log, t0, t1, onset_every=None, bpm=None):
    """Alimenta tramas entre t0 y t1, con ataques cada ``onset_every`` s."""
    done = []
    t = t0
    next_onset = t0 if onset_every else None
    while t < t1:
        o = None
        if next_onset is not None and t >= next_onset:
            o = t
            next_onset += onset_every
        seg = log.update(t, o, bpm)
        if seg:
            done.append(seg)
        t = round(t + FR, 6)
    return done


def test_two_segments_separated_by_silence():
    log = SegmentLog(end_silence_s=1.5)
    assert feed(log, 0.0, 2.0) == []  # silencio inicial: nada
    assert not log.active
    assert feed(log, 2.0, 32.0, onset_every=0.25, bpm=120.0) == []
    assert log.active and abs(log.elapsed(32.0) - 30.0) < 0.05
    done = feed(log, 32.0, 36.0)  # dos compases de silencio
    assert len(done) == 1
    s1 = done[0]
    assert abs(s1.start - 2.0) < 0.02 and abs(s1.duration - 29.75) < 0.05
    assert s1.bpm == 120.0
    done = feed(log, 36.0, 50.0, onset_every=0.35, bpm=171.0) + feed(log, 50.0, 53.0)
    assert [round(s.bpm) for s in log.segments] == [120, 171]


def test_short_bursts_are_ignored():
    log = SegmentLog(end_silence_s=1.5, min_onsets=6, min_duration_s=3.0)
    feed(log, 0.0, 1.0, onset_every=0.2, bpm=None)  # 5 ataques sueltos
    feed(log, 1.0, 4.0)
    assert log.segments == [] and not log.active


def test_bpm_median_ignores_unlocked_frames_and_flush():
    log = SegmentLog()
    feed(log, 0.0, 3.0, onset_every=0.5, bpm=None)  # buscando pulso
    feed(log, 3.0, 10.0, onset_every=0.5, bpm=100.0)
    seg = log.flush()
    assert seg is not None and seg.bpm == 100.0
    assert 0.5 < seg.locked_frac < 0.8
    assert not log.active
