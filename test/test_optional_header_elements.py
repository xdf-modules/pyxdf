import struct

import pytest

from pyxdf import load_xdf
from pyxdf.cli import print_metadata


@pytest.fixture(params=["", "<name />", "<name>EEG</name>"])
def path(request, tmp_path):
    """File with the header elements required by the XDF specification."""
    header = (
        "<channel_count>1</channel_count><nominal_srate>10</nominal_srate>"
        "<channel_format>int8</channel_format>"
    )
    header = struct.pack("<HI", 2, 1) + f"<info>{request.param}{header}</info>".encode()
    samples = struct.pack("<HI", 3, 1) + b"\x01\x01\x08" + struct.pack("<db", 5.0, 7)
    path = tmp_path / "minimal.xdf"
    chunks = [b"\x01" + struct.pack("<B", len(c)) + c for c in (header, samples)]
    path.write_bytes(b"XDF:" + b"".join(chunks))
    return path


def test_load_xdf(path):
    (stream,), _ = load_xdf(path)
    assert stream["info"]["name"] in ([], [None], ["EEG"])
    assert stream["time_series"].tolist() == [[7]]
    assert stream["time_stamps"].tolist() == [5.0]


def test_print_metadata(path, capsys):
    print_metadata.main(str(path))
    output = capsys.readouterr().out
    assert "type None - uid None - shape (1, 1) in 1 segments at 10" in output
