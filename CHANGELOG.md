## [UNRELEASED] - YYYY-MM-DD
### Added
- Add support for Python 3.15 ([#184](https://github.com/xdf-modules/pyxdf/pull/184) by [Clemens Brunner](https://github.com/cbrnr))
- Add the parameter `sort_irregular` to `load_xdf`, which sorts the samples of irregularly sampled streams by their time stamps ([#208](https://github.com/xdf-modules/pyxdf/pull/208) by [Mark Colley](https://github.com/M-Colley))

### Removed
- Drop support for Python 3.10, which has reached end of life ([#184](https://github.com/xdf-modules/pyxdf/pull/184) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Find the next boundary chunk after file corruption even if its signature spans two of the 1 MiB blocks read while scanning, which skipped the data up to a later boundary chunk or the end of the file ([#190](https://github.com/xdf-modules/pyxdf/pull/190) by [Ranjan Sharma](https://github.com/Konseptt))
- Synchronize the samples before a restart of the clock, for example because the computer was restarted during the recording, with the clock offsets from the same time; `load_xdf` used the offsets measured after the restart if the recording began soon after the clock was started ([#199](https://github.com/xdf-modules/pyxdf/pull/199) by [Mark Colley](https://github.com/M-Colley))
- Propagate exceptions raised in the `on_chunk` callback of `load_xdf` instead of logging them as XDF file corruption and skipping all chunks up to the next boundary chunk ([#188](https://github.com/xdf-modules/pyxdf/pull/188) by [Mark Colley](https://github.com/M-Colley))
- Keep the data read so far when a file ends inside a chunk tag or a ClockOffset chunk, which raised `struct.error` in `load_xdf`, and let `resolve_streams` list the streams of such a file ([#189](https://github.com/xdf-modules/pyxdf/pull/189) by [Mark Colley](https://github.com/M-Colley))
- Fit the clock offsets of a stream correctly if some of them have an error above about 0.1 s, which shifted all time stamps of the stream because the robust regression stopped before it converged ([#200](https://github.com/xdf-modules/pyxdf/pull/200) by [Mark Colley](https://github.com/M-Colley))
- Drop a string samples chunk that is cut off at the end of the file instead of returning its last value truncated ([#191](https://github.com/xdf-modules/pyxdf/pull/191) by [Ranjan Sharma](https://github.com/Konseptt))
- Fix `match_streaminfos` with `case_sensitive=False` raising an `AttributeError` for numbers and for fields that are missing in a stream ([#192](https://github.com/xdf-modules/pyxdf/pull/192) by [Ranjan Sharma](https://github.com/Konseptt))
- Let `resolve_streams` continue at the next boundary chunk after damaged data like `load_xdf`, which raised `RuntimeError` for example for files that end with zeros after a crash ([#201](https://github.com/xdf-modules/pyxdf/pull/201) by [Mark Colley](https://github.com/M-Colley))
- Play all samples of each stream in `playback_lsl`, where streams with the same name skipped each other's samples and `--loop` cut off streams that start later than the first one and left them out of all later passes ([#193](https://github.com/xdf-modules/pyxdf/pull/193) by [Mark Colley](https://github.com/M-Colley))
- Open `.xdf.gz` files whose name contains further dots, such as `test_v1.2.xdf.gz`, which raised `OSError: Invalid XDF file` ([#194](https://github.com/xdf-modules/pyxdf/pull/194) by [Mark Colley](https://github.com/M-Colley))
- Fix `playback_lsl --loop` using a complete CPU core after the first pass because it no longer slept between its steps, and fix `LSLPlaybackClock.sleep` raising a `TypeError` for the default `max_sample_rate=None` ([#202](https://github.com/xdf-modules/pyxdf/pull/202) by [Mark Colley](https://github.com/M-Colley))
- Fix `TypeError` in `playback_lsl` for streams with an empty `type`, `acquisition`, `channels` or `channel` element in their header ([#195](https://github.com/xdf-modules/pyxdf/pull/195) by [Mark Colley](https://github.com/M-Colley))
- Return the empty `time_series` of a numeric stream without any samples chunk with the dtype of its `channel_format` instead of `float64` ([#196](https://github.com/xdf-modules/pyxdf/pull/196) by [Mark Colley](https://github.com/M-Colley))
- Load streams without a `name`, which raised `IndexError` or `TypeError`, and let `print_metadata` print streams without a `name`, `type` or `uid` ([#203](https://github.com/xdf-modules/pyxdf/pull/203) by [Mark Colley](https://github.com/M-Colley))
- Exclude segments with zero or negative duration when calculating the effective sampling rate, keeping their samples and timestamps ([#197](https://github.com/xdf-modules/pyxdf/pull/197) by [Aidan Meier](https://github.com/ajmeier2))
- Prevent concurrent reads of separate XDF files from overwriting each other's length prefixes, which could make `load_xdf` and `resolve_streams` skip streams or raise an error ([#198](https://github.com/xdf-modules/pyxdf/pull/198) by [Aidan Meier](https://github.com/ajmeier2))
- Play streams without a `name` or `type` header element in `playback_lsl`, which raised `IndexError` or `RuntimeError`; streams without a name are called `untitled` ([#204](https://github.com/xdf-modules/pyxdf/pull/204) by [Clemens Brunner](https://github.com/cbrnr))
- Do not raise or hang in `load_xdf` and `resolve_streams` for further kinds of damaged files, such as broken or invalid stream headers and wrong chunk lengths or sample counts; a stream with a damaged header is skipped ([#205](https://github.com/xdf-modules/pyxdf/pull/205) by [Clemens Brunner](https://github.com/cbrnr))
- Speed up clock synchronization for large clock offsets, where rounding errors prevented the robust fit from stopping before its maximum number of iterations ([#206](https://github.com/xdf-modules/pyxdf/pull/206) by [Clemens Brunner](https://github.com/cbrnr))
- Synchronize sparse streams such as markers with the correct clock offsets after a restart of the clock in more cases, by using the order of the chunks in the file ([#207](https://github.com/xdf-modules/pyxdf/pull/207) by [Clemens Brunner](https://github.com/cbrnr))
- Play the last samples in `playback_lsl` without `--loop` when their time stamps fall exactly on a playback step boundary ([#210](https://github.com/xdf-modules/pyxdf/pull/210) by [Aidan Meier](https://github.com/ajmeier2))

## [1.18.0] - 2026-10-28
### Changed
- Speed up `load_xdf` by reading each numeric samples chunk at once instead of sample by sample (about 2.5–5x faster on typical EEG recordings with byte-identical time series), only formatting per-chunk debug messages when they are logged, and simplifying the jitter removal and robust clock offset fits ([#180](https://github.com/xdf-modules/pyxdf/pull/180) by [Clemens Brunner](https://github.com/cbrnr))
- Read the file only once when `select_streams` is a list of dicts ([#181](https://github.com/xdf-modules/pyxdf/pull/181) by [Clemens Brunner](https://github.com/cbrnr))

### Removed
- Remove the unused Cython declarations in `pyxdf.pxd`, which were never part of the build and no longer matched the code ([#180](https://github.com/xdf-modules/pyxdf/pull/180) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Drop a numeric samples chunk that is cut off at the end of the file instead of returning its last sample filled with leftover values from the previous sample ([#180](https://github.com/xdf-modules/pyxdf/pull/180) by [Clemens Brunner](https://github.com/cbrnr))
- Fix conversion to `int` for `sample_count` in XDF footer ([#173](https://github.com/xdf-modules/pyxdf/pull/173) by [Clemens Brunner](https://github.com/cbrnr))
- Scope the log level set by `verbose` to the `load_xdf` call, so it no longer overrides the calling application's logging configuration for the rest of the process ([#175](https://github.com/xdf-modules/pyxdf/pull/175) by [Stefan Appelhoff](https://github.com/sappelhoff))
- Stop truncating samples beyond the footer `sample_count` and the last clock offset (introduced in [#150](https://github.com/xdf-modules/xdf-Python/pull/150) and [#158](https://github.com/xdf-modules/xdf-Python/pull/158)), which dropped valid samples; garbage clock offsets are handled by clock reset segmentation since [#167](https://github.com/xdf-modules/xdf-Python/pull/167) ([#176](https://github.com/xdf-modules/pyxdf/issues/176) by [Mathieu Scheltienne](https://github.com/mscheltienne))

## [1.17.5] - 2026-06-15
### Changed
- Precompute the little-endian sample dtype once per stream instead of per sample in `_read_chunk3`, speeding up loading of large numeric streams (~8% faster on a 553k-sample, 99-channel EEG recording) with byte-identical output ([#170](https://github.com/xdf-modules/pyxdf/pull/170) by [Stefan Appelhoff](https://github.com/sappelhoff))

### Fixed
- Fix `playback_lsl.py` for cases where no metadata is available in the to-be-streamed XDF file ([#160](https://github.com/xdf-modules/pyxdf/pull/160) by [Stefan Appelhoff](https://github.com/sappelhoff))

## [1.17.4] - 2026-03-25
### Fixed
- Skip linear dejittering for streams flagged with `can_drop_samples` to prevent dropped-frame streams from being shifted too early in time ([#165](https://github.com/xdf-modules/xdf-Python/pull/165) by [Clemens Brunner](https://github.com/cbrnr))
- Fix detection of clock sync corruption in additional cases ([#167](https://github.com/xdf-modules/xdf-Python/pull/167) by [Alin G. Chitu](https://github.com/agchitu))

## [1.17.3] - 2026-01-20
### Fixed
- Improve detection and truncation of anomalous samples causing clock synchronization corruption ([#158](https://github.com/xdf-modules/xdf-Python/pull/158) by [Mathieu Scheltienne](https://github.com/mscheltienne))

## [1.17.2] - 2026-01-07
### Added
- Add new `case_sensitive` parameter to `match_streaminfos`, defaulting to `True` to maintain previous behavior; when `False`, stream properties are matched more leniently ([#134](https://github.com/xdf-modules/pyxdf/pull/134) by [Stefan Appelhoff](https://github.com/sappelhoff))
- Expose detected clock segments (used in synchronization) as `stream["info"]["clock_segments"]` ([#131](https://github.com/xdf-modules/pyxdf/pull/131) by [Jamie Forth](https://github.com/jamieforth))

### Changed
- Segment at negative time intervals when dejittering by considering the absolute time difference ([#140](https://github.com/xdf-modules/pyxdf/pull/140) by [Benedikt Ehinger](https://github.com/behinger) and [Jamie Forth](https://github.com/jamieforth))

### Fixed
- Ensure empty stream segments are initialized ([#129](https://github.com/xdf-modules/pyxdf/pull/129) by [Jamie Forth](https://github.com/jamieforth))
- Uniformly calculate effective sample rate as `(len(time_stamps) - 1) / duration` ([#129](https://github.com/xdf-modules/pyxdf/pull/129) by [Jamie Forth](https://github.com/jamieforth))
- Handle `LinAlgError` (with warning) during synchronization ([#131](https://github.com/xdf-modules/pyxdf/pull/131) by [Jamie Forth](https://github.com/jamieforth))
- Fix synchronization for streams with clock resets and MAD calculation used in clock value segmentation ([#131](https://github.com/xdf-modules/pyxdf/pull/131) by [Jamie Forth](https://github.com/jamieforth))
- Fix file playback when not looping ([#136](https://github.com/xdf-modules/pyxdf/pull/136) by [Chadwick Boulay](https://github.com/cboulay))
- Fix clock synchronization corruption caused by garbage data when outlet closes before inlet ([#150](https://github.com/xdf-modules/xdf-Python/pull/150) by [Jesse Livezey](https://github.com/JesseLivezey) and [Mathieu Scheltienne](https://github.com/mscheltienne))
- Fix `UserWarning` emitted by `numpy.divide` in NumPy 2.4+ ([#146](https://github.com/xdf-modules/pyxdf/pull/146) by [Mathieu Scheltienne](https://github.com/mscheltienne))

## [1.17.1] - 2025-10-13
⚠️ **YANKED:** This release was yanked from PyPI on 2025-10-27 due to a severe regression regarding effective sampling frequency and clock segments calculation.

## [1.17.0] - 2025-01-07
### Fixed
- Expose detected segment (used in dejittering) as `stream["info"]["segments"]` ([#117](https://github.com/xdf-modules/pyxdf/pull/117) by [Robert Guggenberger](https://github.com/agricolab))
- A non-looping playback of an XDF file will no longer lead to a `TypeError` ([#119](https://github.com/xdf-modules/pyxdf/pull/119) by [Stefan Appelhoff](https://github.com/sappelhoff))
- Reported segments now have the correct sample stop, are no longer duplicated, and empty streams return segments as an empty array rather than [0, -1] ([#121](https://github.com/xdf-modules/pyxdf/pull/121) by [Jamie Forth](https://github.com/jamieforth))

### Changed
- Rename `pyxdf.examples` module to `pyxdf.cli` ([#118](https://github.com/xdf-modules/xdf-Python/pull/118) by [Clemens Brunner](https://github.com/cbrnr))
- Reverse logic of `--loop` argument in `pyxdf.cli.playback_lsl.py` to be more in line with standard practice: Supplying `--loop` will loop, whereas omitting `--loop` will NOT loop ([#119](https://github.com/xdf-modules/pyxdf/pull/119) by [Stefan Appelhoff](https://github.com/sappelhoff))

## [1.16.8] - 2024-07-18
### Fixed
- Fix reading numeric array data on big-endian hosts ([#98](https://github.com/xdf-modules/pyxdf/pull/98) by [Ben Beasley](https://github.com/musicinmybrain))

## [1.16.7] - 2024-07-17
### Added
- Add `clock_times` and `clock_values` to stream dictionary ([#105](https://github.com/xdf-modules/pyxdf/pull/105) by [Fabian Grosch](https://github.com/expensne))

## [1.16.6] - 2024-04-18
### Changed
- Minimum required Python version is now 3.9 ([#100](https://github.com/xdf-modules/xdf-Python/pull/100) by [Clemens Brunner](https://github.com/cbrnr))

## [1.16.5] - 2024-01-12
### Added
- Added compatibility with Python 3.12 ([#96](https://github.com/xdf-modules/xdf-Python/pull/96) by [Clemens Brunner](https://github.com/cbrnr))

## [1.16.4] - 2023-01-09
### Fixed
- Fix invalid `np.object` type ([#87](https://github.com/xdf-modules/xdf-Python/pull/87) by [Clemens Brunner](https://github.com/cbrnr))
- Fix robust fit for large timestamps ([#73](https://github.com/xdf-modules/xdf-Python/pull/73) by [Chadwick Boulay](https://github.com/cboulay))
- Fix loading stream with no samples when `dejitter_timestamps=False` ([#82](https://github.com/xdf-modules/xdf-python/pull/82) by [Robert Guggenberger](https://github.com/agricolab))

## [1.16.3] - 2020-08-07
### Added
- Add Cython type hints (requires optional local compilation) ([#17](https://github.com/xdf-modules/xdf-python/pull/17) by [Tristan Stenner](https://github.com/tstenner))

### Fixed
- Handle XDF files with corrupt chunk headers (missing stream IDs) more gracefully ([#62](https://github.com/xdf-modules/xdf-python/pull/62) by [Robert Guggenberger](https://github.com/agricolab))

- Treat `nominal_srate` field as float to fix parsing errors ([#65](https://github.com/xdf-modules/xdf-python/pull/62) by [Robert Guggenberger](https://github.com/agricolab) and [#68](https://github.com/xdf-modules/xdf-Python/pull/68) by [Clemens Brunner](https://github.com/cbrnr))

### Changed
- `load_xdf` now requires keyword-only arguments after the first two arguments ([#59](https://github.com/xdf-modules/xdf-python/pull/59) by [Christian Kothe](https://github.com/chkothe))

## [1.16.2] - 2019-10-23
### Added
- Allow loading from already opened file objects, e.g. in-memory files or network streams ([#51](https://github.com/xdf-modules/xdf-python/pull/51) by [Tristan Stenner](https://github.com/tstenner))
- Add CI tests with example data ([#49](https://github.com/xdf-modules/xdf-Python/pull/49) by [Clemens Brunner](https://github.com/cbrnr))

### Fixed
- Compare nominal to effective sampling rates only for regularly sampled streams ([#47](https://github.com/xdf-modules/xdf-Python/pull/47) by [Clemens Brunner](https://github.com/cbrnr))
- More robust error recovery for compressed corrupted files ([#50](https://github.com/xdf-modules/xdf-python/pull/50) by [Tristan Stenner](https://github.com/tstenner))

### Changed
- Speed up loading of numerical data ([#46](https://github.com/xdf-modules/xdf-python/pull/46) by [Tristan Stenner](https://github.com/tstenner))
- Avoid/suppress some NumPy warnings ([#48](https://github.com/xdf-modules/xdf-Python/pull/48) by [Clemens Brunner](https://github.com/cbrnr))

## [1.16.1] - 2019-09-28
### Fixed
- Remove Python 2 compatibility from `setup.py` ([#45](https://github.com/xdf-modules/xdf-Python/pull/45) by [Clemens Brunner](https://github.com/cbrnr))

## [1.16.0] - 2019-09-27
### Added
- Add option to load only specific streams ([#24](https://github.com/xdf-modules/xdf-Python/pull/24) by [Clemens Brunner](https://github.com/cbrnr))
- Add `verbose` argument to `load_xdf` ([#42](https://github.com/xdf-modules/xdf-Python/pull/42) by [Chadwick Boulay](https://github.com/cboulay))

### Fixed
- Fix bug in jitter removal ([#35](https://github.com/xdf-modules/xdf-python/pull/35) by [Alessandro D'Amico](https://github.com/ollie-d))
- Add compatibility with Python 3.5 by converting Pathlike objects to str for file open functions ([#37](https://github.com/xdf-modules/xdf-python/pull/37) by [hankso](https://github.com/hankso))

### Changed
- Refactor jitter removal code to be more readable ([#36](https://github.com/xdf-modules/xdf-python/pull/36) by [Chadwick Boulay](https://github.com/cboulay))

## [1.15.2] - 2019-06-07
### Added
- Store unique stream ID inside the `["info"]["stream_id"]` dict value ([#19](https://github.com/xdf-modules/xdf-Python/pull/19) by [Clemens Brunner](https://github.com/cbrnr))

## [1.15.1] - 2019-04-26
### Added
- Support pathlib objects ([#7](https://github.com/xdf-modules/xdf-Python/pull/7) by [Clemens Brunner](https://github.com/cbrnr))
- Allow example script to be called with an optional XDF file name (e.g. `python -m pyxdf.example` or `python -m pyxdf.example xdf_file.xdf`) ([#10](https://github.com/xdf-modules/xdf-Python/pull/10) by [Tristan Stenner](https://github.com/tstenner))

### Fixed
- Use correct data types ([#2](https://github.com/xdf-modules/xdf-Python/pull/2) by [Tristan Stenner](https://github.com/tstenner))
- Streams are not sorted by name anymore ([#3](https://github.com/xdf-modules/xdf-Python/pull/3) by [Clemens Brunner](https://github.com/cbrnr))
- Support older NumPy versions < 1.14 ([#4](https://github.com/xdf-modules/xdf-Python/pull/4) by [Clemens Brunner](https://github.com/cbrnr))
- Pass correct on_chunk argument ([#5](https://github.com/xdf-modules/xdf-Python/pull/5) by [Clemens Brunner](https://github.com/cbrnr))
- Fix `_scan_forward` ([#6](https://github.com/xdf-modules/xdf-Python/pull/6) by [Clemens Brunner](https://github.com/cbrnr))

### Changed
- Pull `StreamData` class and chunk 3 reader out of `load_xdf` ([#13](https://github.com/xdf-modules/xdf-Python/pull/13) by [Tristan Stenner](https://github.com/tstenner))
