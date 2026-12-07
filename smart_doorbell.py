#!/usr/bin/env python3
"""Offline smart doorbell: detect faces, recognise known people, capture and log each visitor.

Pipeline: camera -> YuNet face detection -> SFace embedding -> cosine similarity against the
enrolled faces -> Known / Unknown -> display + snapshot + CSV log. Everything runs locally.

Camera source (first match wins): --source, then $DOORBELL_SOURCE, then $RTSP_URL, then 0.

  python smart_doorbell.py                                  # laptop webcam
  python smart_doorbell.py --source /dev/video0 --cam-size 1280x720 --headless   # Pi + USB camera
  python smart_doorbell.py --source 'rtsp://USER:PASS@CAMERA_IP:554/PATH'        # network camera

A visitor "rings" when the same result (Known person / Unknown) is seen for --stable-frames
frames in a row. That event is printed, saved as a snapshot, and appended to the CSV log.
It re-arms after nobody has been visible for --absent-seconds.
"""
import argparse
import csv
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from doorbell_common import (CAMERA_HINT, PRIVATE_DIR, add_camera_args, best_match, detect_faces,
                             draw_results, embed_face, has_display, label_text, largest_face,
                             load_known_faces, load_models, open_camera, redact)
import cv2


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="cosine similarity needed to count as Known (default 0.5)")
    ap.add_argument("--detect-score", type=float, default=0.8, help="YuNet score threshold")
    ap.add_argument("--max-width", type=int, default=640,
                    help="shrink frames wider than this before detecting (0 = off)")
    ap.add_argument("--stable-frames", type=int, default=3,
                    help="frames in a row with the same result before it counts")
    ap.add_argument("--absent-seconds", type=float, default=3.0,
                    help="how long nobody is visible before the doorbell re-arms")
    ap.add_argument("--camera-timeout", type=float, default=60.0,
                    help="stop if no frame arrives for this many seconds")
    ap.add_argument("--capture-dir", default=str(PRIVATE_DIR / "captures"))
    ap.add_argument("--log-file", default=str(PRIVATE_DIR / "doorbell_log.csv"))
    ap.add_argument("--no-capture", action="store_true", help="do not save snapshots")
    ap.add_argument("--headless", action="store_true", help="never open a window")
    ap.add_argument("--show", action="store_true", help="force the window on")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run)")
    return ap.parse_args()


def main():
    args = parse_args()

    people = load_known_faces()
    if not people:
        raise SystemExit("No enrolled faces found.\nRun enroll_face.py first.")
    detector, recognizer = load_models(args.detect_score)
    show = args.show or (not args.headless and has_display())

    source = open_camera(args)

    capture_dir = Path(args.capture_dir)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_capture:
        capture_dir.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["timestamp", "result", "person", "similarity",
                      "faces_in_frame", "snapshot"])

    print("Smart Doorbell started.")
    print(f"  source:    {redact(source.source)}  ({source.frame_size()[0]}x{source.frame_size()[1]})")
    print("  enrolled:  " + ", ".join(f"{n} ({len(s)} samples)" for n, s in people.items()))
    print(f"  threshold: {args.threshold}   display: {'window' if show else 'headless'}")
    print(f"  log:       {log_path}" + ("" if args.no_capture else f"\n  snapshots: {capture_dir}"))
    print("Press Q in the window, or Ctrl+C, to quit.\n")

    state = None                 # who is "at the door": None, "unknown" or an enrolled name
    candidate, streak = None, 0
    last_seen = last_frame = start = time.time()
    last_warn = 0.0
    frames = events = 0
    frame_times = deque(maxlen=30)
    status = "Waiting for a visitor"

    try:
        while True:
            now = time.time()
            if args.duration and now - start > args.duration:
                break
            frame = source.read(timeout=1.0)
            if frame is None:
                if source.finished:
                    print("End of video.")
                    break
                if now - last_frame > args.camera_timeout:
                    print(f"No camera frames for {args.camera_timeout:.0f} s - stopping.\n"
                          f"{CAMERA_HINT}")
                    break
                if now - last_warn > 5:
                    print("Waiting for the camera...")
                    last_warn = now
                continue
            last_frame = now
            frames += 1
            frame_times.append(time.perf_counter())

            faces, small, scale = detect_faces(detector, frame, args.max_width)
            results = []
            for face in faces:
                name, score = best_match(embed_face(recognizer, frame, face, scale), people)
                results.append((face, name if score >= args.threshold else None, score))

            primary = largest_face(results, key=lambda r: r[0]) if results else None
            current = None if primary is None else (primary[1] or "unknown")

            # --- smoothing: a result only counts once it repeats for a few frames ---
            if current == candidate:
                streak += 1
            else:
                candidate, streak = current, 1
            if current is not None:
                last_seen = now

            if candidate is None:
                if state is not None and now - last_seen >= args.absent_seconds:
                    state = None
                    status = "Waiting for a visitor"
            elif streak >= args.stable_frames and candidate != state:
                state = candidate
                events += 1
                label = label_text(None if state == "unknown" else state)
                status = f"{label} ({primary[2]:.2f})"
                snapshot = ""
                if not args.no_capture:
                    stamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                    slug = re.sub(r"[^A-Za-z0-9_-]", "_", state)
                    path = capture_dir / f"{stamp_file}_{slug}.jpg"
                    image = draw_results(frame.copy(), results, 1.0 / scale)
                    if cv2.imwrite(str(path), image):
                        snapshot = path.name
                    else:
                        print("  (could not save the snapshot)")
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{stamp}] {label}  similarity {primary[2]:.2f}  faces {len(results)}"
                      + (f"  -> {snapshot}" if snapshot else ""))
                log.writerow([stamp, "Unknown" if state == "unknown" else "Known",
                              "" if state == "unknown" else state, f"{primary[2]:.3f}",
                              len(results), snapshot])
                log_file.flush()

            if show:
                view = draw_results(small.copy(), results)
                fps = 0.0
                if len(frame_times) > 1:
                    fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                cv2.putText(view, f"{status}   {fps:.1f} FPS", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                try:
                    cv2.imshow("Offline Smart Doorbell", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    print("Could not open a window here - continuing without one.")
                    show = False
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        source.close()
        log_file.close()
        if show:
            cv2.destroyAllWindows()

    elapsed = max(time.time() - start, 1e-9)
    print(f"\nProcessed {frames} frames in {elapsed:.0f} s ({frames / elapsed:.1f} FPS), "
          f"{events} doorbell event(s).")
    if source.reconnects:
        print(f"The camera connection dropped and reconnected {source.reconnects} time(s).")


if __name__ == "__main__":
    main()
