import struct

import pytest

from pyxdf import load_xdf, resolve_streams


def _chunk(tag, content, stream_id=None, length=None):
    body = struct.pack("<H", tag)
    if stream_id is not None:
        body += struct.pack("<I", stream_id)
    body += content
    return b"\x08" + struct.pack("<Q", len(body) if length is None else length) + body


def _header(stream_id, channel_format="int8", srate="10"):
    xml = (
        f"<info><channel_count>1</channel_count><nominal_srate>{srate}</nominal_srate>"
        f"<channel_format>{channel_format}</channel_format></info>"
    )
    return _chunk(2, xml.encode(), stream_id)


def _sample(stream_id, value=7):
    return _chunk(3, b"\x01\x01\x08" + struct.pack("<db", 5.0, value), stream_id)


BROKEN_HEADERS = {
    "xml": _chunk(2, b"<info><channel_co", 2),
    "channel_format": _header(2, channel_format="strinw"),
    "nominal_srate": _header(2, srate="q0"),
    "no info": _chunk(2, b"<other />", 2),
}


def _load(tmp_path, *chunks, only_listed=()):
    path = tmp_path / "damaged.xdf"
    path.write_bytes(b"XDF:" + b"".join(chunks))
    streams, _ = load_xdf(path)
    ids = [s["info"]["stream_id"] for s in streams]
    listed = [info["stream_id"] for info in resolve_streams(path)]
    assert listed == sorted([*ids, *only_listed])
    return {s["info"]["stream_id"]: s["time_series"].tolist() for s in streams}


@pytest.mark.parametrize("damage", BROKEN_HEADERS)
def test_damaged_stream_header(tmp_path, damage):
    """Only the stream with the damaged header is lost."""
    header = BROKEN_HEADERS[damage]
    # resolve_streams does not interpret the channel format
    only_listed = [2] if damage == "channel_format" else []
    offset = _chunk(4, struct.pack("<dd", 5.0, 0.0), 2)
    footer = _chunk(6, b"<info />", 2)
    chunks = [_header(1), header, _sample(2), offset, footer, _sample(1)]
    streams = _load(tmp_path, *chunks, only_listed=only_listed)
    assert streams == {1: [[7]]}


def test_damaged_file_header(tmp_path):
    assert _load(tmp_path, _chunk(1, b"<info"), _header(1), _sample(1)) == {1: [[7]]}


@pytest.mark.parametrize(
    "chunk",
    [
        _chunk(4, struct.pack("<dd", 5.0, 0.0), 2),  # ClockOffset of unknown stream
        _chunk(6, b"<info />", 2),  # StreamFooter of unknown stream
    ],
)
def test_chunk_of_unknown_stream(tmp_path, chunk):
    assert _load(tmp_path, _header(1), chunk, _sample(1)) == {1: [[7]]}


@pytest.mark.parametrize("tag", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("length", [1, 2**40, 2**64 - 1])
def test_wrong_chunk_length(tmp_path, tag, length):
    """Data read before a chunk with an impossible length is kept."""
    chunk = _chunk(tag, b"", 1 if tag in [2, 3, 4, 6] else None, length=length)
    assert _load(tmp_path, _header(1), _sample(1), chunk) == {1: [[7]]}


@pytest.mark.parametrize("channel_format", ["int8", "string"])
def test_wrong_number_of_samples(tmp_path, channel_format):
    samples = _chunk(3, b"\x08" + struct.pack("<Q", 2**62), 1)
    path = tmp_path / "damaged.xdf"
    path.write_bytes(b"XDF:" + _header(1, channel_format) + samples)
    (stream,), _ = load_xdf(path)
    assert len(stream["time_series"]) == 0
