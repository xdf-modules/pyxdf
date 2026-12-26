import io
import struct

import numpy as np
import pytest

from pyxdf import load_xdf


def _chunk(tag, content):
    body = struct.pack("<HI", tag, 1) + content
    return b"\x04" + struct.pack("<I", len(body)) + body


def _record(segments, order="recorded"):
    """Record markers while the clock of their stream restarts between segments.

    segments contains the clock time at the start, the duration, the time of the
    recording computer at the start and the marker times of each segment.
    """
    header = (
        b"<info><channel_count>1</channel_count><nominal_srate>0</nominal_srate>"
        b"<channel_format>int8</channel_format></info>"
    )
    offsets, samples, events, expected = [], [], [], []
    for start, duration, recorder, markers in segments:
        for t in range(0, duration, 5):
            content = struct.pack("<dd", start + t, recorder - start)
            events.append((recorder + t, _chunk(4, content)))
            offsets.append(events[-1][1])
        for t in markers:
            content = b"\x01\x01\x08" + struct.pack("<db", start + t, 0)
            events.append((recorder + t + 0.5, _chunk(3, content)))
            samples.append(events[-1][1])
            expected.append(recorder + t)
    chunks = [chunk for _, chunk in sorted(events, key=lambda event: event[0])]
    if order == "offsets first":
        chunks = offsets + samples
    elif order == "offsets last":
        chunks = samples + offsets
    return io.BytesIO(b"XDF:" + _chunk(2, header) + b"".join(chunks)), expected


@pytest.mark.parametrize(
    "markers",
    [
        ([300], [100]),  # within the clock times of both segments
        ([], [100, 200]),  # only after the restart
        ([300, 500], []),  # only before the restart
        ([100, 599.8], [0.2, 100]),  # next to the restart
    ],
)
def test_restart_with_overlapping_clock_times(markers):
    """The order of the chunks tells which clock a marker was measured with."""
    first, second = markers
    file, expected = _record([(100, 600, 1000, first), (40, 600, 1700, second)])
    (stream,), _ = load_xdf(file)
    np.testing.assert_allclose(stream["time_stamps"], expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("order", ["offsets first", "offsets last"])
def test_restart_with_other_chunk_order(order):
    """The order of the chunks is ignored if it does not fit the time stamps."""
    markers = np.arange(0, 600, 10)
    segments = [(100, 600, 1000, markers), (40, 600, 1700, markers)]
    file, expected = _record(segments, order)
    (stream,), _ = load_xdf(file)
    np.testing.assert_allclose(stream["time_stamps"], expected, rtol=0, atol=1e-6)
