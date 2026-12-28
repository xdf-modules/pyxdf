"""Tests for the playback_lsl command line tool."""

import numpy as np
import pytest

try:
    from pyxdf.cli import playback_lsl
except (ImportError, RuntimeError):  # pylsl or the liblsl binary is missing
    pytest.skip("playback_lsl needs pylsl and liblsl", allow_module_level=True)


def _stream(name, time_stamps, values, srate):
    info = {
        "name": [name],
        "type": ["test"],
        "channel_count": ["1"],
        "nominal_srate": [str(srate)],
        "channel_format": ["int32"],
        "source_id": [name],
    }
    return {
        "info": info,
        "time_stamps": np.array(time_stamps, dtype=float),
        "time_series": np.array(values).reshape(-1, 1),
    }


@pytest.mark.parametrize("max_sample_rate", [None, 0, 100])
@pytest.mark.parametrize("rate", [1, 2])
def test_clock_sleeps_in_all_loops(monkeypatch, max_sample_rate, rate):
    now = [100.0]
    slept = []

    def sleep(duration):
        slept.append(duration)
        now[0] += duration + 1e-4  # the other work of an iteration

    monkeypatch.setattr(playback_lsl.pylsl, "local_clock", lambda: now[0])
    monkeypatch.setattr(playback_lsl.time, "sleep", sleep)
    clock = playback_lsl.LSLPlaybackClock(
        rate=rate, loop_time=1.0, max_sample_rate=max_sample_rate
    )
    while now[0] < 105:
        clock.update()
        clock.sleep()
    assert np.mean(slept) > 0.002


def _play(monkeypatch, streams, *, loop):
    """Run main() for 40 s of a fake clock and return the values of each outlet."""
    now = [100.0]
    pushed = []

    class Outlet:
        def __init__(self, info):
            self.values = []
            pushed.append(self.values)

        def push_chunk(self, data, timestamp):
            self.values.extend(np.ravel(data).tolist())

        push_sample = push_chunk

    def sleep(duration):
        now[0] += 0.05
        if now[0] > 140.0:
            raise KeyboardInterrupt  # looped playback has no other end

    monkeypatch.setattr(playback_lsl.pyxdf, "load_xdf", lambda f: (streams, None))
    monkeypatch.setattr(playback_lsl.pylsl, "StreamOutlet", Outlet)
    monkeypatch.setattr(playback_lsl.pylsl, "local_clock", lambda: now[0])
    monkeypatch.setattr(playback_lsl.time, "sleep", sleep)
    playback_lsl.main("file.xdf", loop=loop)
    return pushed


def test_streams_with_same_name_are_played_completely(monkeypatch):
    first = _stream("amp", range(10), range(10), 1)
    second = _stream("amp", range(10), range(100, 110), 1)
    pushed = _play(monkeypatch, [first, second], loop=False)
    assert pushed == [list(range(10)), list(range(100, 110))]


def test_play_single_marker(monkeypatch):
    # The fake clock has not advanced when the first step ends at zero.
    markers = _stream("markers", [5], [1], 0)
    assert _play(monkeypatch, [markers], loop=False) == [[1]]


def test_play_markers_on_last_step_boundary(monkeypatch):
    # At 1 Hz the first step ends at 0.5 s, exactly on the last two markers.
    amp = _stream("amp", [0], [42], 1)
    markers = _stream("markers", [0, 0.5, 0.5], [1, 2, 3], 0)
    assert _play(monkeypatch, [amp, markers], loop=False) == [[42], [1, 2, 3]]


def test_loop_repeats_stream_that_starts_late(monkeypatch):
    early = _stream("early", range(11), range(11), 1)
    late = _stream("late", range(5, 16), range(100, 111), 1)
    pushed = _play(monkeypatch, [early, late], loop=True)
    # The file lasts 16 s, so 40 s hold two complete passes.
    assert pushed[0][:22] == 2 * list(range(11))
    assert pushed[1][:22] == 2 * list(range(100, 111))


def test_loop_plays_marker_at_end_of_file(monkeypatch):
    markers = _stream("markers", [0, 5, 10], [1, 2, 3], 0)
    pushed = _play(monkeypatch, [markers], loop=True)
    assert pushed[0][:9] == 3 * [1, 2, 3]


@pytest.mark.parametrize("empty", [{}, {"name": [None], "type": [None]}])
def test_stream_info_without_optional_elements(empty):
    header = {
        "channel_count": ["1"],
        "nominal_srate": ["10"],
        "channel_format": ["int8"],
        **empty,
    }
    info = playback_lsl._create_info_from_xdf_stream_header(header)
    assert info.name() == "untitled"
    assert info.type() == ""
    assert info.source_id() == ""
