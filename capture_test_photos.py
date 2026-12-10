#!/usr/bin/env python3
"""Take a series of test photos with the doorbell camera, for evaluate_threshold.py.

  python capture_test_photos.py test_photos/kyle --count 12 --source /dev/video0 --cam-size 1280x720
  python capture_test_photos.py test_photos/unknown --count 12 --source /dev/video0 --cam-size 1280x720

One photo is saved every few seconds. A countdown is printed first so the person can get into
place, and the first frames are thrown away because a USB camera needs a moment to settle its
exposure. Ask the person to change their head angle and distance a little between photos.
"""
import argparse
import time
from pathlib import Path

import cv2

from doorbell_common import add_camera_args, open_camera


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="where to save, e.g. test_photos/kyle or test_photos/unknown")
    add_camera_args(ap)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between photos")
    ap.add_argument("--countdown", type=int, default=5, help="seconds before the first photo")
    ap.add_argument("--prefix", default="", help="file name prefix (default: the folder name)")
    args = ap.parse_args()

    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or folder.name
    existing = len(list(folder.glob(f"{prefix}_*.jpg")))

    source = open_camera(args)
    saved, last_frame = 0, None
    try:
        # Keep reading so the camera settles and the frame we save is recent.
        def wait(seconds):
            nonlocal last_frame
            end = time.time() + seconds
            while time.time() < end:
                frame = source.read(timeout=1.0)
                if frame is not None:
                    last_frame = frame

        for left in range(args.countdown, 0, -1):
            print(f"Starting in {left}...", flush=True)
            wait(1.0)
        while saved < args.count:
            wait(args.interval)
            if last_frame is None:
                print("No camera frame yet, trying again.")
                continue
            saved += 1
            path = folder / f"{prefix}_{existing + saved:02d}.jpg"
            cv2.imwrite(str(path), last_frame)
            print(f"Saved {path}  ({saved}/{args.count}) - change your angle a little", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
    print(f"Done: {saved} photo(s) in {folder}")


if __name__ == "__main__":
    main()
