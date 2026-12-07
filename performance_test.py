#!/usr/bin/env python3
"""Measure FPS and per-stage latency of the full pipeline, and write a results file.

  python performance_test.py --label laptop_stationary
  python performance_test.py --label pi_moving --source /dev/video0 --cam-size 1280x720 --headless

Run it once for each condition you want to report (for example laptop vs Raspberry Pi,
stationary vs moving). Results are printed and saved to performance_results_<label>.md.

Note: "Average FPS" counts frames actually processed, so it can never exceed the camera's own
frame rate. Detection/recognition/processing times show what the models cost on their own.
"""
import argparse
import platform
import time

import numpy as np

from doorbell_common import (CAMERA_HINT, add_camera_args, best_match, cpu_temp_c, detect_faces,
                             device_model, draw_results, embed_face, has_display,
                             load_known_faces, load_models, open_camera, pi_throttled, redact)
import cv2


def peak_memory_mb():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024) if platform.system() == "Darwin" else peak / 1024
    except ImportError:
        return None  # Windows


def stat(values, scale=1000.0):
    return (f"{np.mean(values) * scale:.2f}", f"{np.percentile(values, 95) * scale:.2f}") \
        if values else ("n/a", "n/a")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--label", default=platform.node() or "test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--detect-score", type=float, default=0.8)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    people = load_known_faces()
    if not people:
        print("No enrolled faces - timing detection and embedding only (no matching).")
    detector, recognizer = load_models(args.detect_score)
    show = has_display() and not args.headless
    source = open_camera(args)

    detection, recognition, processing = [], [], []
    frames = frames_with_faces = faces_processed = 0
    frame_size = small_size = None
    temp_start, last_warn = cpu_temp_c(), 0.0

    print(f"Performance test: {args.seconds:.0f} s on {redact(source.source)}")
    print("Look at the camera" + (" (press Q to stop early)." if show else "."))
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < args.seconds:
            frame = source.read(timeout=1.0)
            if frame is None:
                if source.finished:
                    break
                if time.perf_counter() - last_warn > 5:
                    print("Waiting for the camera...")
                    last_warn = time.perf_counter()
                continue
            t_frame = time.perf_counter()
            frame_size = (frame.shape[1], frame.shape[0])

            t0 = time.perf_counter()
            faces, small, scale = detect_faces(detector, frame, args.max_width)
            detection.append(time.perf_counter() - t0)
            small_size = (small.shape[1], small.shape[0])

            results = []
            for face in faces:
                t0 = time.perf_counter()
                embedding = embed_face(recognizer, frame, face, scale)
                name, score = best_match(embedding, people) if people else (None, 0.0)
                recognition.append(time.perf_counter() - t0)
                results.append((face, name if score >= args.threshold else None, score))
            if faces:
                frames_with_faces += 1
                faces_processed += len(faces)

            if show:
                cv2.imshow("Doorbell Performance Test", draw_results(small.copy(), results))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            processing.append(time.perf_counter() - t_frame)
            frames += 1
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.perf_counter() - start
        source.close()
        if show:
            cv2.destroyAllWindows()

    if frames == 0:
        raise SystemExit("No frames were processed.\n" + CAMERA_HINT)

    fps = frames / elapsed
    det_mean, det_p95 = stat(detection)
    rec_mean, rec_p95 = stat(recognition)
    proc_mean, proc_p95 = stat(processing)
    temp_end, throttled, memory = cpu_temp_c(), pi_throttled(), peak_memory_mb()

    rows = [
        ("Test duration (s)", f"{elapsed:.2f}"),
        ("Total frames", f"{frames}"),
        ("Average FPS", f"{fps:.2f}"),
        ("Average detection time (ms)", det_mean),
        ("95th percentile detection time (ms)", det_p95),
        ("Average recognition time (ms)", rec_mean),
        ("95th percentile recognition time (ms)", rec_p95),
        ("Average frame processing time (ms)", proc_mean),
        ("95th percentile frame processing time (ms)", proc_p95),
        ("Frames with a face", f"{frames_with_faces}"),
        ("Faces processed", f"{faces_processed}"),
    ]
    if memory:
        rows.append(("Peak memory (MB)", f"{memory:.0f}"))
    if temp_start is not None:
        rows.append(("CPU temperature start / end (C)", f"{temp_start:.1f} / {temp_end:.1f}"))
    if throttled:
        rows.append(("Pi throttling flags (0x0 = none)", throttled))

    print("\n===== PERFORMANCE RESULTS =====")
    for label, value in rows:
        print(f"{label}: {value}")
    print("================================")

    model = device_model()
    out = [f"# Performance results - {args.label}", "", "## Experimental setup", "",
           f"- Platform: {model or platform.platform()}",
           f"- Python {platform.python_version()}, OpenCV {cv2.__version__}",
           f"- Camera source: {redact(source.source)}",
           f"- Frame size: {frame_size[0]}x{frame_size[1]}, processed at "
           f"{small_size[0]}x{small_size[1]}",
           "- Face detector: YuNet; face recognizer: SFace",
           f"- Enrolled people: {len(people)} ({sum(len(s) for s in people.values())} embeddings)",
           f"- Cosine similarity threshold: {args.threshold}",
           f"- Test duration: {elapsed:.0f} seconds", "",
           "## Results", "", "| Metric | Value |", "|---|---:|"]
    out += [f"| {label} | {value} |" for label, value in rows]
    path = f"performance_results_{args.label}.md"
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
