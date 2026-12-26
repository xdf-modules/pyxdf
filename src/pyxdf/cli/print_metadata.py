# Authors: Christian Kothe & the Intheon pyxdf team
#          Tristan Stenner
#          Chadwick Boulay
#
# License: BSD (2-clause)
import argparse
import logging
from os.path import abspath, dirname, join

import pyxdf


def main(fname: str):
    logging.basicConfig(level=logging.DEBUG)  # Use logging.INFO to reduce output
    streams, _ = pyxdf.load_xdf(fname)

    print(f"Found {len(streams)} streams:")
    for ix, stream in enumerate(streams):
        info = stream["info"]
        # these header elements are optional
        name, type_, uid = (info.get(k, [None])[0] for k in ("name", "type", "uid"))
        msg = (
            "Stream {}: {} - type {} - uid {} - shape {} in {} segments at {} "
            "(effective {}) Hz"
        )
        print(
            msg.format(
                ix + 1,
                name,
                type_,
                uid,
                (int(info["channel_count"][0]), len(stream["time_stamps"])),
                len(info["segments"]),
                info["nominal_srate"][0],
                info["effective_srate"],
            )
        )
        if any(stream["time_stamps"]):
            duration = stream["time_stamps"][-1] - stream["time_stamps"][0]
            print(f"\tDuration: {duration} s")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print a XDF file's metadata")
    parser.add_argument(
        "-f",
        type=str,
        help="Path to the XDF file",
        default=abspath(join(dirname(__file__), "..", "..", "..", "xdf_sample.xdf")),
    )
    args = parser.parse_args()
    main(args.f)
