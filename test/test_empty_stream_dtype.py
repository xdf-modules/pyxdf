import struct

import numpy as np
import pytest

from pyxdf import load_xdf


def _chunk(tag, content):
    chunk = struct.pack("<H", tag) + content
    return b"\x04" + struct.pack("<I", len(chunk)) + chunk


@pytest.mark.parametrize(
    "fmt, dtype",
    [
        ("int8", np.int8),
        ("int16", np.int16),
        ("int32", np.int32),
        ("int64", np.int64),
        ("float32", np.float32),
        ("double64", np.float64),
    ],
)
def test_stream_without_samples_keeps_channel_format(tmp_path, fmt, dtype):
    """A stream without any samples chunk has the declared dtype."""
    header = (
        "<info><name>empty</name><channel_count>2</channel_count>"
        f"<nominal_srate>10</nominal_srate><channel_format>{fmt}</channel_format>"
        "</info>"
    )
    path = tmp_path / "empty.xdf"
    path.write_bytes(b"XDF:" + _chunk(2, struct.pack("<I", 1) + header.encode()))

    streams, _ = load_xdf(path)

    assert streams[0]["time_series"].dtype == dtype
    assert streams[0]["time_series"].shape == (0, 2)
