#!/usr/bin/env python3
"""Enroll a known person: store face embeddings in private_data/faces/<name>.npy.

  python enroll_face.py --name kyle                       # webcam, press E to capture a sample
  python enroll_face.py --name kyle --source /dev/video0 --cam-size 1280x720   # USB camera on the Pi
  python enroll_face.py --name kyle --auto                # no keyboard needed (headless / Pi)
  python enroll_face.py --name kyle --photos my_photos/   # from a folder of photos

Tips: enroll with the SAME camera, position and lighting the doorbell will use, and vary your
head angle a little between samples. Re-running with the same --name replaces that person's
samples (use --append to add to them). Run once per person to enroll several people.
"""
import argparse
import re
import time

from doorbell_common import (FACES_DIR, IMAGE_EXTENSIONS, add_camera_args, detect_faces,
                             draw_results, embed_face, has_display, load_models, open_camera,
                             redact)
import cv2
import numpy as np
from pathlib import Path

PROMPTS = ["Look straight at the camera", "Turn your head slightly to the left",
           "Turn your head slightly to the right", "Tilt your chin up a little",
           "Tilt your chin down a little", "Smile", "Look straight again"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="known", help="who is being enrolled (letters/digits/_/-)")
    ap.add_argument("--samples", type=int, default=5, help="samples to capture (default 5)")
    add_camera_args(ap)
    ap.add_argument("--photos", help="enroll from a folder of photos instead of a camera")
    ap.add_argument("--auto", action="store_true",
                    help="capture automatically every --interval seconds (no keyboard)")
    ap.add_argument("--interval", type=float, default=2.5, help="seconds between auto samples")
    ap.add_argument("--timeout", type=float, default=180, help="give up after this many seconds")
    ap.add_argument("--append", action="store_true", help="add to existing samples")
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--detect-score", type=float, default=0.8)
    ap.add_argument("--min-face", type=float, default=0.08,
                    help="smallest face width, as a fraction of the frame width (default 0.08)")
    return ap.parse_args()


def save(name, embeddings, append):
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    path = FACES_DIR / f"{name}.npy"
    database = np.vstack(embeddings).astype(np.float32)
    if append and path.exists():
        database = np.vstack([np.load(path, allow_pickle=False), database])
    np.save(path, database)
    print(f"\nEnrollment successful for '{name}'!")
    print("Database shape:", database.shape)
    print(f"Saved to {path}")


def enroll_from_photos(args, detector, recognizer):
    folder = Path(args.photos)
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    embeddings = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        image = cv2.imread(str(path))
        if image is None:
            print(f"  unreadable: {path.name}")
            continue
        faces, _, scale = detect_faces(detector, image, args.max_width)
        if len(faces) != 1:
            print(f"  skipped {path.name}: found {len(faces)} faces (need exactly 1)")
            continue
        embeddings.append(embed_face(recognizer, image, faces[0], scale).copy())
        print(f"  enrolled {path.name}")
    if not embeddings:
        raise SystemExit("No usable photos - nothing saved.")
    save(args.name, embeddings, args.append)


def enroll_from_camera(args, detector, recognizer):
    source = open_camera(args)
    show = has_display() and not args.auto
    print(f"Camera: {redact(source.source)}  {source.frame_size()[0]}x{source.frame_size()[1]}")
    print("Press E to capture a sample, Q to quit." if show else
          f"Automatic mode: one sample about every {args.interval:g} s.")

    embeddings = []
    start = time.time()
    next_capture = start + 3.0  # a moment to get ready
    last_hint = 0.0
    try:
        while len(embeddings) < args.samples:
            now = time.time()
            if now - start > args.timeout:
                print("Timed out.")
                break
            frame = source.read(timeout=1.0)
            if frame is None:
                if source.finished:
                    print("End of video.")
                    break
                continue
            faces, small, scale = detect_faces(detector, frame, args.max_width)
            big_enough = [f for f in faces if f[2] >= args.min_face * small.shape[1]]
            key = -1
            if show:
                view = draw_results(small.copy(), [(f, args.name, f[14]) for f in faces])
                cv2.putText(view, f"Samples: {len(embeddings)}/{args.samples}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                try:
                    cv2.imshow("Smart Doorbell - Enrollment", view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("Could not open a window - switching to automatic mode.")
                    show = False
                if key == ord("q"):
                    break
            wants = key == ord("e") if show else now >= next_capture
            if not wants:
                continue
            if len(faces) != 1 or len(big_enough) != 1:
                if now - last_hint > 3:
                    print("Please show exactly one face, close enough to the camera.")
                    last_hint = now
                continue
            embeddings.append(embed_face(recognizer, frame, faces[0], scale).copy())
            print(f"Sample {len(embeddings)}/{args.samples} captured.")
            if len(embeddings) < args.samples:
                print("  next: " + PROMPTS[len(embeddings) % len(PROMPTS)])
            next_capture = time.time() + args.interval
    finally:
        source.close()
        if show:
            cv2.destroyAllWindows()

    if len(embeddings) == args.samples:
        save(args.name, embeddings, args.append)
    else:
        print(f"Enrollment incomplete ({len(embeddings)}/{args.samples}). Nothing saved.")
        raise SystemExit(1)


def main():
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name) or args.name.lower() == "unknown":
        raise SystemExit("--name may only use letters, digits, _ and -, and cannot be 'unknown'.")
    detector, recognizer = load_models(args.detect_score)
    if args.photos:
        enroll_from_photos(args, detector, recognizer)
    else:
        print(f"Enrolling '{args.name}'.  First prompt: {PROMPTS[0]}")
        enroll_from_camera(args, detector, recognizer)


if __name__ == "__main__":
    main()
