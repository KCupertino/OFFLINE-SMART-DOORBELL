#!/usr/bin/env python3
"""Check that the camera works (USB camera, webcam, video file or RTSP URL).

  python camera_test.py --list                  # which camera numbers deliver pictures?
  python camera_test.py                         # webcam 0, window if possible
  python camera_test.py --source /dev/video0 --cam-size 1280x720 --headless   # Raspberry Pi
  python camera_test.py --source 'rtsp://USER:PASS@IP:554/PATH'   # network camera

headless mode counts frames for a few seconds, prints the resolution and frame rate, and
saves one frame so you can copy it back and look at it (scp).
"""
import argparse
import time

from doorbell_common import (CAMERA_HINT, add_camera_args, find_cameras, has_display, open_camera,
                             redact)
import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--list", action="store_true", help="list camera numbers that work, then exit")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=5, help="headless: how long to measure")
    ap.add_argument("--output", default="camera_test.jpg")
    args = ap.parse_args()

    if args.list:
        cams = find_cameras()
        if not cams:
            raise SystemExit("No working camera found.\n" + CAMERA_HINT)
        for name, w, h in cams:
            print(f"  {name}: delivers {w}x{h} pictures  ->  --source {name}")
        print("A USB camera often shows up twice (the second entry is a metadata node); "
              "use the first one that works.")
        return

    source = open_camera(args)
    show = has_display() and not args.headless
    print(f"Camera opened: {redact(source.source)} ({source.frame_size()[0]}x{source.frame_size()[1]})" + ("  Press Q to close." if show else ""))

    frames, first, start = 0, None, time.time()
    try:
        while show or time.time() - start < args.seconds:
            frame = source.read(timeout=3.0)
            if frame is None:
                if source.finished:
                    break
                print("Could not read a camera frame.")
                if time.time() - start > 20:
                    break
                continue
            frames += 1
            if first is None:
                first = frame.copy()
                print(f"First frame received: {frame.shape[1]}x{frame.shape[0]} pixels")
            if show:
                cv2.imshow("Smart Doorbell - Camera Test", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.time() - start
    if first is None:
        raise SystemExit("No frames received.\n" + CAMERA_HINT)
    print(f"Received {frames} frames in {elapsed:.1f} s (about {frames / elapsed:.1f} FPS).")
    if not show:
        cv2.imwrite(args.output, first)
        print(f"Saved one frame to {args.output}")


if __name__ == "__main__":
    main()
