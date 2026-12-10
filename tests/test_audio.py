import threading

import numpy as np
import soundfile as sf

from livetap.audio.file_input import FileInput
from livetap.audio.ringbuffer import RingBuffer


def test_ringbuffer_wraps_and_reports_absolute_index():
    rb = RingBuffer(10)
    rb.write(np.arange(6, dtype=np.float32))
    idx, x = rb.read(4)
    assert idx == 0 and x.tolist() == [0, 1, 2, 3]
    rb.write(np.arange(6, 12, dtype=np.float32))  # da la vuelta
    idx, x = rb.read(8)
    assert idx == 4 and x.tolist() == list(range(4, 12))
    assert rb.overflows == 0


def test_ringbuffer_overflow_drops_oldest_and_keeps_clock():
    rb = RingBuffer(8)
    rb.write(np.arange(12, dtype=np.float32))
    idx, x = rb.read(8)
    # se perdieron las 4 más viejas, pero el índice sigue siendo absoluto
    assert idx == 4 and x[0] == 4 and x[-1] == 11


def test_ringbuffer_timeout_and_blocking_read():
    rb = RingBuffer(16)
    assert rb.read(4, timeout=0.01) is None
    t = threading.Timer(0.05, lambda: rb.write(np.ones(4, dtype=np.float32)))
    t.start()
    r = rb.read(4, timeout=1.0)
    assert r is not None and r[1].sum() == 4


def test_file_input_fast_mode(tmp_path):
    sr = 8000
    data = np.linspace(-0.5, 0.5, 1000).astype(np.float32)
    path = tmp_path / "x.wav"
    sf.write(path, data, sr, subtype="FLOAT")
    src = FileInput(str(path), realtime=False)
    src.start()
    out, idxs = [], []
    while (r := src.read(256)) is not None:
        idxs.append(r[0])
        out.append(r[1])
    assert idxs == [0, 256, 512, 768]
    joined = np.concatenate(out)
    assert len(joined) == 1024 and np.allclose(joined[:1000], data) and not joined[1000:].any()
    assert src.finished
