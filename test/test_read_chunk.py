import io
import logging
import struct

import numpy as np
import pytest

from pyxdf import load_xdf, resolve_streams
from pyxdf.pyxdf import (
    StreamData,
    _parse_numeric_samples,
    _read_varlen_int,
    _robust_fit,
    _scan_forward,
)

SRATE = 100
T0 = 1000.123


def _varlen(n):
    return b"\x01" + struct.pack("<B", n) if n < 256 else b"\x04" + struct.pack("<I", n)


def _chunk(tag, content, stream_id=None, len_delta=0):
    body = struct.pack("<H", tag)
    if stream_id is not None:
        body += struct.pack("<I", stream_id)
    body += content
    return _varlen(len(body) + len_delta) + body


def _header(fmt, nchns):
    return {
        "info": {
            "channel_count": [str(nchns)],
            "nominal_srate": [str(SRATE)],
            "channel_format": [fmt],
        }
    }


def _samples(data, stamps, has_ts):
    """Encode the content of a [Samples] chunk."""
    parts = [_varlen(len(data))]
    for values, stamp, flag in zip(data, stamps, has_ts):
        parts.append(b"\x08" + struct.pack("<d", stamp) if flag else b"\x00")
        parts.append(values.astype(values.dtype.newbyteorder("<")).tobytes())
    return b"".join(parts)


def _make_stream(fmt="float32", nchns=3, nsamples=200, chunk_size=10, mode="all"):
    """Create samples, the time stamps the reader should return, and the chunks."""
    rng = np.random.default_rng(1)
    data = (rng.standard_normal((nsamples, nchns)) * 100).astype(
        StreamData(_header(fmt, nchns)).dtype
    )
    true_stamps = T0 + np.arange(nsamples) / SRATE + rng.normal(0, 1e-4, nsamples)
    has_ts = {
        "all": np.ones(nsamples, dtype=bool),
        "none": np.zeros(nsamples, dtype=bool),
        "first": np.arange(nsamples) % chunk_size == 0,
        "mixed": rng.random(nsamples) < 0.5,
    }[mode]
    # time stamps without a value are deduced from the previous one
    stamps = np.zeros(nsamples)
    last = 0.0
    for k in range(nsamples):
        last = true_stamps[k] if has_ts[k] else last + 1 / SRATE
        stamps[k] = last
    chunks = [
        _samples(
            data[i : i + chunk_size],
            true_stamps[i : i + chunk_size],
            has_ts[i : i + chunk_size],
        )
        for i in range(0, nsamples, chunk_size)
    ]
    return data, stamps, chunks


def _make_file(fmt, nchns, chunks, len_deltas=None, srate=SRATE):
    hdr = (
        "<?xml version='1.0'?><info><name>Test</name><type>EEG</type>"
        f"<channel_count>{nchns}</channel_count><nominal_srate>{srate}</nominal_srate>"
        f"<channel_format>{fmt}</channel_format></info>"
    ).encode()
    parts = [
        b"XDF:",
        _chunk(1, b"<?xml version='1.0'?><info><version>1.0</version></info>"),
        _chunk(2, hdr, 1),
    ]
    len_deltas = len_deltas or [0] * len(chunks)
    parts += [_chunk(3, c, 1, d) for c, d in zip(chunks, len_deltas)]
    return b"".join(parts)


def _load(raw):
    streams, _ = load_xdf(
        io.BytesIO(raw), synchronize_clocks=False, dejitter_timestamps=False
    )
    return streams[0]


@pytest.mark.parametrize("dejitter", [False, True])
@pytest.mark.parametrize("stamps", [[1.0, 1.0], [2.0, 1.0]])
def test_effective_srate_without_positive_duration(stamps, dejitter):
    data = np.array([[1], [2]], dtype=np.int16)
    chunk = _samples(data, stamps, [True, True])
    streams, _ = load_xdf(
        io.BytesIO(_make_file("int16", 1, [chunk])),
        synchronize_clocks=False,
        dejitter_timestamps=dejitter,
    )
    stream = streams[0]
    assert stream["info"]["effective_srate"] == 0
    np.testing.assert_array_equal(stream["time_stamps"], stamps)
    np.testing.assert_array_equal(stream["time_series"], data)


def test_on_chunk_exception_reaches_caller():
    """An exception raised by the on_chunk callback is not treated as corruption."""
    data, _, chunks = _make_stream()
    raw = _make_file("float32", data.shape[1], chunks)

    def on_chunk(values, stamps, info, stream_id):
        raise ValueError("bug in user callback")

    with pytest.raises(ValueError, match="bug in user callback"):
        load_xdf(io.BytesIO(raw), on_chunk=on_chunk)


def test_on_chunk_result_is_used_for_every_chunk():
    """The values returned by the on_chunk callback replace those of each chunk."""
    data, stamps, chunks = _make_stream()
    raw = _make_file("float32", data.shape[1], chunks)
    calls = []

    def on_chunk(values, stamps, info, stream_id):
        calls.append(stream_id)
        return values * 2, stamps, info

    streams, _ = load_xdf(
        io.BytesIO(raw),
        on_chunk=on_chunk,
        synchronize_clocks=False,
        dejitter_timestamps=False,
    )
    assert calls == [1] * len(chunks)
    np.testing.assert_array_equal(streams[0]["time_series"], data * 2)
    np.testing.assert_array_equal(streams[0]["time_stamps"], stamps)


def test_interleaved_reads():
    """A second reader cannot overwrite the first reader's length prefix."""
    data, stamps, chunks = _make_stream(nsamples=10)
    raw = io.BytesIO(_make_file("float32", data.shape[1], chunks))

    class InterleavedReader(io.RawIOBase):
        def readinto(self, buf):
            n = raw.readinto(buf)
            if n == 1:
                # Simulate another file reading a four-byte length before we return.
                _read_varlen_int(io.BytesIO(_varlen(256)))
            return n

        def tell(self):
            return raw.tell()

    streams, _ = load_xdf(
        InterleavedReader(), synchronize_clocks=False, dejitter_timestamps=False
    )
    assert len(streams) == 1
    np.testing.assert_array_equal(streams[0]["time_series"], data)
    np.testing.assert_array_equal(streams[0]["time_stamps"], stamps)


@pytest.mark.parametrize(
    "fmt", ["int8", "int16", "int32", "int64", "float32", "double64"]
)
@pytest.mark.parametrize("mode", ["all", "none", "first", "mixed"])
def test_read_numeric_samples(fmt, mode):
    """Samples and (deduced) time stamps are read exactly."""
    data, stamps, chunks = _make_stream(fmt=fmt, mode=mode)
    stream = _load(_make_file(fmt, data.shape[1], chunks))
    assert stream["time_series"].dtype == data.dtype
    assert stream["time_series"].flags.writeable
    np.testing.assert_array_equal(stream["time_series"], data)
    np.testing.assert_array_equal(stream["time_stamps"], stamps)


@pytest.mark.parametrize("mode", ["all", "none", "first", "mixed"])
@pytest.mark.parametrize("len_delta", [-100, -9, -8, -1, 1, 8, 9, 1000])
@pytest.mark.parametrize("wrong_chunk", [0, -1])
def test_read_numeric_samples_wrong_chunk_length(mode, len_delta, wrong_chunk):
    """Samples are still read if the chunk length does not match the samples."""
    data, stamps, chunks = _make_stream(mode=mode)
    # a wrong length in the first chunk must not affect later chunks, and a length in
    # the last chunk that reaches past the end of the file must not drop it
    len_deltas = [0] * len(chunks)
    len_deltas[wrong_chunk] = len_delta
    stream = _load(_make_file("float32", data.shape[1], chunks, len_deltas))
    np.testing.assert_array_equal(stream["time_series"], data)
    np.testing.assert_array_equal(stream["time_stamps"], stamps)


@pytest.mark.parametrize("mode", ["all", "none", "first", "mixed"])
@pytest.mark.parametrize("cut", [1, 4, 9, 13])
def test_read_numeric_samples_truncated(mode, cut, caplog):
    """A chunk cut off at the end of the file is dropped instead of misread."""
    data, stamps, chunks = _make_stream(mode=mode)
    raw = _make_file("float32", data.shape[1], chunks)[:-cut]
    with caplog.at_level(logging.ERROR, logger="pyxdf.pyxdf"):
        stream = _load(raw)
    assert "corruption" in caplog.text
    n = len(data) - 10  # the last chunk is dropped
    np.testing.assert_array_equal(stream["time_series"], data[:n])
    np.testing.assert_array_equal(stream["time_stamps"], stamps[:n])


@pytest.mark.parametrize("cut", range(1, 14))
def test_read_string_samples_truncated(cut, caplog):
    """A string chunk cut off at the end of the file is dropped instead of misread."""
    chunks = [
        _varlen(1) + b"\x08" + struct.pack("<d", stamp) + _varlen(len(value)) + value
        for stamp, value in [(T0, b"start"), (T0 + 1, b"stimulus/left")]
    ]
    raw = _make_file("string", 1, chunks)[:-cut]
    with caplog.at_level(logging.ERROR, logger="pyxdf.pyxdf"):
        stream = _load(raw)
    assert "corruption" in caplog.text
    assert stream["time_series"] == [["start"]]
    np.testing.assert_array_equal(stream["time_stamps"], [T0])


def _clock_offset(time, value):
    return _chunk(4, struct.pack("<dd", time, value), 1)


def _file_with_clock_offsets(nsamples=40, chunk_size=10):
    """Create a file in which a ClockOffset chunk follows every samples chunk."""
    data, stamps, chunks = _make_stream(nsamples=nsamples, chunk_size=chunk_size)
    parts = [_make_file("float32", data.shape[1], [])]
    for i, c in enumerate(chunks):
        parts += [_chunk(3, c, 1), _clock_offset(T0 + i, 0.01 * i)]
    return data, stamps, parts


@pytest.mark.parametrize("kept", range(1, 24))
def test_read_file_cut_in_last_clock_offset_chunk(kept, caplog):
    """A file cut off inside a ClockOffset chunk keeps earlier data and logs an error."""
    data, stamps, parts = _file_with_clock_offsets()
    raw = b"".join(parts[:-1]) + parts[-1][:kept]
    with caplog.at_level(logging.ERROR, logger="pyxdf.pyxdf"):
        stream = _load(raw)
    assert "corrupt" in caplog.text
    np.testing.assert_array_equal(stream["time_series"], data)
    np.testing.assert_array_equal(stream["time_stamps"], stamps)
    assert stream["clock_times"] == [T0 + i for i in range(3)]
    assert stream["clock_values"] == [0.01 * i for i in range(3)]


@pytest.mark.parametrize("kept", range(1, 24))
def test_resolve_streams_file_cut_in_last_clock_offset_chunk(kept, tmp_path):
    """resolve_streams lists the streams of a file cut off inside a ClockOffset chunk."""
    _, _, parts = _file_with_clock_offsets()
    path = tmp_path / "cut.xdf"
    path.write_bytes(b"".join(parts[:-1]) + parts[-1][:kept])
    infos = resolve_streams(str(path))
    assert [info["stream_id"] for info in infos] == [1]


def test_resolve_streams_damaged_file(tmp_path, caplog):
    """resolve_streams finds the same streams as load_xdf after damaged data."""
    _, _, chunks = _make_stream()
    raw = _make_file("float32", 3, chunks)
    boundary = _chunk(5, bytes.fromhex("43a546dccbf5410fb30ed5467383cbe4"))
    second = _make_file("float32", 3, chunks)[len(b"XDF:") :]
    second = second.replace(struct.pack("<HI", 2, 1), struct.pack("<HI", 2, 2))
    second = second.replace(struct.pack("<HI", 3, 1), struct.pack("<HI", 3, 2))
    path = tmp_path / "damaged.xdf"
    # A crash can leave zeros at the end of a file
    for content, expected in [
        (raw + bytes(100), [1]),
        (raw + bytes(100) + boundary + second, [1, 2]),
    ]:
        path.write_bytes(content)
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="pyxdf.pyxdf"):
            infos = resolve_streams(str(path))
        assert "corruption" in caplog.text
        assert [info["stream_id"] for info in infos] == expected
        streams, _ = load_xdf(str(path))
        assert [stream["info"]["stream_id"] for stream in streams] == expected


def test_read_numeric_samples_empty_chunk():
    """Chunks without samples are read without affecting the deduced time stamps."""
    data, stamps, chunks = _make_stream(mode="first")
    chunks.insert(1, _varlen(0))
    stream = _load(_make_file("float32", data.shape[1], chunks))
    np.testing.assert_array_equal(stream["time_series"], data)
    np.testing.assert_array_equal(stream["time_stamps"], stamps)


@pytest.mark.parametrize(
    "has_ts, extra_bytes",
    [
        ([True, True, False], 8),  # sized as if every sample had a time stamp
        ([True, False, False], -8),  # sized as if no sample had a time stamp
        ([True, False, False], 8),  # sized for more time stamps than flagged
        ([False, True, False], -1),  # sized for fewer time stamps than flagged
    ],
)
def test_parse_numeric_samples_flag_mismatch(has_ts, extra_bytes):
    """Time stamp flags that do not match the number of bytes are detected."""
    s = StreamData(_header("float32", 2))
    data = np.ones((len(has_ts), 2), dtype=np.float32)
    buf = _samples(data, np.ones(len(has_ts)), has_ts)[2:]  # without [NumSamples]
    buf = buf + b"\x00" * extra_bytes if extra_bytes > 0 else buf[:extra_bytes]
    assert _parse_numeric_samples(buf, len(has_ts), s) is None


def _robust_fit_reference(A, y, rho=1, iters=1000):
    """Original ADMM implementation of _robust_fit, before it was simplified."""
    A = np.copy(A)
    offset = np.min(A[:, 1])
    A[:, 1] -= offset
    Aty = np.dot(A.T, y)
    L = np.linalg.cholesky(np.dot(A.T, A))
    U = L.T
    z = np.zeros_like(y)
    u = z
    x = z
    for _ in range(iters):
        x = np.linalg.solve(U, (np.linalg.solve(L, Aty + np.dot(A.T, z - u))))
        d = np.dot(A, x) - y + u
        d_inv = np.zeros_like(d)
        np.divide(1, d, out=d_inv, where=d != 0)
        tmp = np.maximum(0, (1 - (1 + 1 / rho) * np.abs(d_inv)))
        z = rho / (1 + rho) * d + 1 / (1 + rho) * tmp * d
        u = d - z
    x[0] -= x[1] * offset
    return x


@pytest.mark.parametrize("n", [2, 20, 500])
@pytest.mark.parametrize("rho", [0.5, 1, 2])
def test_robust_fit_matches_reference(n, rho):
    """The solution is the same as the one of the original ADMM solver."""
    rng = np.random.default_rng(n)
    winsor_threshold = 1e-4
    t = np.sort(rng.uniform(1e4, 1e4 + 5 * n, n))
    v = 0.01 + 2e-6 * (t - 1e4) + rng.normal(0, 1e-5, n)
    v[rng.choice(n, max(1, n // 10), replace=False)] += 5e-3  # outliers
    A = np.column_stack([np.ones(n), t / winsor_threshold])
    y = v / winsor_threshold
    np.testing.assert_allclose(
        _robust_fit(A, y), _robust_fit_reference(A, y, rho=rho), rtol=1e-9
    )


@pytest.mark.parametrize("outlier", [-771221.25, -2, 0.5, 20])
@pytest.mark.parametrize("n", [12, 60])
def test_robust_fit_large_outliers(n, outlier):
    """The size of outliers does not affect the fit."""
    rng = np.random.default_rng(n)
    winsor_threshold = 1e-4
    t = 1000 + 5.0 * np.arange(n)
    offsets = 0.5 + 1e-5 * t
    v = offsets + rng.normal(0, 1e-5, n)
    v[n // 4] += outlier
    A = np.column_stack([np.ones(n), t / winsor_threshold])
    x = _robust_fit(A, v / winsor_threshold)
    np.testing.assert_allclose(
        np.dot(A, x) * winsor_threshold, offsets, rtol=0, atol=1e-4
    )


@pytest.mark.parametrize("offset", [-17, -16, -15, -8, -1, 0, 1])
@pytest.mark.parametrize("nblocks", [1, 2])
def test_scan_forward_signature_across_blocks(offset, nblocks):
    """A boundary signature is found even if it spans two of the blocks read."""
    signature = bytes.fromhex("43a546dccbf5410fb30ed5467383cbe4")
    start = nblocks * 2**20 + offset
    f = io.BytesIO(b"\x00" * start + signature + b"next chunk")
    assert _scan_forward(f)
    assert f.read() == b"next chunk"


@pytest.mark.parametrize("sort_irregular", [False, True])
def test_sort_irregular_numeric(sort_irregular):
    """Irregular numeric streams are sorted stably only when sort_irregular=True."""
    data = np.array([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=np.float32)
    stamps = np.array([3.0, 1.0, 2.0, 1.0])
    chunks = [
        _samples(data[:2], stamps[:2], [True, True]),
        _samples(data[2:], stamps[2:], [True, True]),
    ]
    raw = _make_file("float32", 2, chunks, srate=0)

    streams, _ = load_xdf(
        io.BytesIO(raw),
        synchronize_clocks=False,
        sort_irregular=sort_irregular,
    )
    stream = streams[0]
    expected_order = [1, 3, 2, 0] if sort_irregular else [0, 1, 2, 3]
    assert stream["time_series"].dtype == np.float32
    np.testing.assert_array_equal(stream["time_stamps"], stamps[expected_order])
    np.testing.assert_array_equal(stream["time_series"], data[expected_order])


def test_sort_irregular_string():
    """Irregular string streams are sorted by time stamp when sort_irregular=True."""
    rows = [
        (3.0, [b"c1", b"c2"]),
        (1.0, [b"a1", b"a2"]),
        (2.0, [b"b1", b"b2"]),
        (1.0, [b"a3", b"a4"]),
    ]
    chunk = _varlen(len(rows)) + b"".join(
        b"\x08" + struct.pack("<d", ts) + b"".join(_varlen(len(v)) + v for v in vals)
        for ts, vals in rows
    )
    raw = _make_file("string", 2, [chunk], srate=0)

    streams, _ = load_xdf(
        io.BytesIO(raw),
        synchronize_clocks=False,
        sort_irregular=True,
    )
    stream = streams[0]
    np.testing.assert_array_equal(stream["time_stamps"], [1.0, 1.0, 2.0, 3.0])
    assert stream["time_series"] == [
        ["a1", "a2"],
        ["a3", "a4"],
        ["b1", "b2"],
        ["c1", "c2"],
    ]


def test_sort_irregular_leaves_regular_stream_unchanged():
    """Regular streams are not reordered even when sort_irregular=True."""
    data = np.array([[10], [20], [30]], dtype=np.int16)
    stamps = np.array([3.0, 1.0, 2.0])
    chunk = _samples(data, stamps, [True, True, True])
    raw = _make_file("int16", 1, [chunk], srate=SRATE)

    streams, _ = load_xdf(
        io.BytesIO(raw),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        sort_irregular=True,
    )
    np.testing.assert_array_equal(streams[0]["time_stamps"], stamps)
    np.testing.assert_array_equal(streams[0]["time_series"], data)


@pytest.mark.parametrize("nsamples", [0, 1])
def test_sort_irregular_empty_or_single_sample(nsamples):
    """Empty and single-sample irregular streams keep their shape and dtype."""
    data = np.arange(nsamples * 2, dtype=np.int32).reshape(nsamples, 2)
    stamps = np.arange(nsamples, dtype=np.float64) + 5.0
    chunks = [_samples(data, stamps, [True] * nsamples)] if nsamples else []
    raw = _make_file("int32", 2, chunks, srate=0)

    streams, _ = load_xdf(
        io.BytesIO(raw),
        synchronize_clocks=False,
        sort_irregular=True,
    )
    assert streams[0]["time_series"].dtype == np.int32
    assert streams[0]["time_series"].shape == (nsamples, 2)
    np.testing.assert_array_equal(streams[0]["time_stamps"], stamps)
    np.testing.assert_array_equal(streams[0]["time_series"], data)


@pytest.mark.parametrize(
    ("offset", "expected_times", "expected_ids", "expected_segments"),
    [
        (10.0, [0.0, 2.0, 20.0, 21.0], [2, 1, 4, 3], [(0, 1), (2, 3)]),
        # the samples after the reset lie between those before it
        (-8.5, [0.0, 1.5, 2.0, 2.5], [2, 4, 1, 3], []),
    ],
)
def test_sort_irregular_with_clock_sync_and_reset(
    offset, expected_times, expected_ids, expected_segments, caplog
):
    """Clock segments are kept only if sorting does not mix their samples."""
    data = np.array([[1], [2], [3], [4]], dtype=np.int16)
    # The first two samples (local ~100s, offset -100s) are synchronized to ~0s, the
    # clock restarts, and the last two samples have local time stamps of ~10s.
    stamps = np.array([102.0, 100.0, 11.0, 10.0])
    chunks = [
        _samples(data[:2], stamps[:2], [True, True]),
        _samples(data[2:], stamps[2:], [True, True]),
    ]
    raw = _make_file("int16", 1, chunks, srate=0) + (
        _clock_offset(99.0, -100.0)
        + _clock_offset(103.0, -100.0)
        + _clock_offset(9.0, offset)
        + _clock_offset(12.0, offset)
    )

    (stream,), _ = load_xdf(
        io.BytesIO(raw),
        synchronize_clocks=True,
        sort_irregular=True,
    )
    np.testing.assert_allclose(stream["time_stamps"], expected_times, atol=1e-12)
    np.testing.assert_array_equal(stream["time_series"][:, 0], expected_ids)
    assert stream["info"]["clock_segments"] == expected_segments
    # there is only one warning about the clock segments
    assert ("Omitting clock-segments" in caplog.text) == (not expected_segments)
    assert ("clock-segments differ" in caplog.text) == bool(expected_segments)


@pytest.mark.parametrize("offset", [0, 1e6, 1.7e9])
def test_robust_fit_converges_for_large_offsets(offset, monkeypatch):
    """Large clock offsets do not require more iterations."""
    rng = np.random.default_rng(0)
    winsor_threshold = 1e-4
    t = 1000 + 5.0 * np.arange(100)
    v = offset + rng.normal(0, 1e-4, len(t))
    A = np.column_stack([np.ones(len(t)), t / winsor_threshold])
    iterations = []
    cholesky = np.linalg.cholesky

    def count(a):
        iterations.append(1)
        return cholesky(a)

    monkeypatch.setattr(np.linalg, "cholesky", count)
    _robust_fit(A, v / winsor_threshold)
    assert len(iterations) < 100
