"""Tests for stream header conversion in the playback_lsl command line tool."""

import pytest

try:
    from pyxdf.cli import playback_lsl
except (ImportError, RuntimeError):  # pylsl or the liblsl binary is missing
    pytest.skip("playback_lsl needs pylsl and liblsl", allow_module_level=True)


def test_empty_header_elements():
    """_xml2dict returns None for an empty XML element."""
    header = {
        "name": ["markers"],
        "type": [None],
        "channel_count": ["1"],
        "nominal_srate": ["0"],
        "channel_format": ["string"],
        "source_id": ["id"],
    }
    info = playback_lsl._create_info_from_xdf_stream_header(header)
    assert info.type() == ""


@pytest.mark.parametrize(
    "desc",
    [
        {"acquisition": [None]},
        {"channels": [None]},
        {"channels": [{"channel": [None]}]},
    ],
)
def test_empty_desc_elements(desc):
    header = {
        "name": ["eeg"],
        "type": ["EEG"],
        "channel_count": ["1"],
        "nominal_srate": ["100"],
        "channel_format": ["float32"],
        "source_id": ["id"],
        "desc": [desc],
    }
    info = playback_lsl._create_info_from_xdf_stream_header(header)
    assert info.name() == "eeg"
