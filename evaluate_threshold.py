#!/usr/bin/env python3
"""Test recognition accuracy with different people and choose the similarity threshold.

Put TEST photos (never the same photos used for enrollment) in folders named after the truth:

  test_photos/
      kyle/        photos of enrolled person "kyle"
      athiniraj/   photos of enrolled person "athiniraj"
      unknown/     photos of people who are NOT enrolled

  python evaluate_threshold.py test_photos
  python evaluate_threshold.py test_photos --threshold 0.45     # list mistakes at 0.45

For each photo the closest enrolled person and similarity are found. The script then tries
thresholds from 0.10 to 0.80 and reports, for each, how many known people were recognised,
confused with someone else, or rejected, and how many strangers were wrongly accepted.
A wrongly accepted stranger (false accept) is the worst error for a doorbell.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from doorbell_common import (IMAGE_EXTENSIONS, best_match, detect_faces, embed_face,
                             largest_face, load_known_faces, load_models)
import cv2


def evaluate(rows, threshold):
    c = dict(known_ok=0, wrong_person=0, false_reject=0, unknown_ok=0, false_accept=0)
    for _, truth, name, score in rows:
        predicted = name if score >= threshold else "unknown"
        if truth == "unknown":
            c["unknown_ok" if predicted == "unknown" else "false_accept"] += 1
        elif predicted == truth:
            c["known_ok"] += 1
        elif predicted == "unknown":
            c["false_reject"] += 1
        else:
            c["wrong_person"] += 1
    c["accuracy"] = (c["known_ok"] + c["unknown_ok"]) / len(rows)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--threshold", type=float, default=0.5, help="threshold to report mistakes at")
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--detect-score", type=float, default=0.8)
    ap.add_argument("--csv", default="threshold_results.csv")
    args = ap.parse_args()

    people = load_known_faces()
    if not people:
        raise SystemExit("No enrolled faces found. Run enroll_face.py first.")
    detector, recognizer = load_models(args.detect_score)
    root = Path(args.folder)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")

    rows, no_face = [], []
    for folder in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")):
        truth = folder.name if folder.name.lower() != "unknowns" else "unknown"
        truth = "unknown" if truth.lower() == "unknown" else truth
        if truth != "unknown" and truth not in people:
            print(f"Skipping '{folder.name}': nobody enrolled with that name "
                  f"(enrolled: {', '.join(people)}). Rename it to 'unknown' for strangers.")
            continue
        for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
            image = cv2.imread(str(path))
            if image is None:
                continue
            faces, _, scale = detect_faces(detector, image, args.max_width)
            if not faces:
                no_face.append(path)
                continue
            face = largest_face(faces)
            name, score = best_match(embed_face(recognizer, image, face, scale), people)
            rows.append((str(path), truth, name, score))
    if not rows:
        raise SystemExit("No test photos with a detectable face were found.")

    with open(args.csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "truth", "closest_person", "similarity"])
        for path, truth, name, score in rows:
            writer.writerow([path, truth, name, f"{score:.3f}"])

    print(f"\n{len(rows)} photos scored ({len(no_face)} skipped: no face found).")
    known = [s for _, t, _, s in rows if t != "unknown"]
    strangers = [s for _, t, _, s in rows if t == "unknown"]
    if known:
        print(f"Similarity of known people to themselves: min {min(known):.2f}, "
              f"mean {np.mean(known):.2f}")
    if strangers:
        print(f"Similarity of strangers to their closest match: max {max(strangers):.2f}, "
              f"mean {np.mean(strangers):.2f}")

    print(f"\n=== Mistakes at threshold {args.threshold:.2f} ===")
    mistakes = 0
    for path, truth, name, score in rows:
        predicted = name if score >= args.threshold else "unknown"
        if predicted != truth:
            mistakes += 1
            print(f"  {path}\n    truth: {truth}   closest: {name}   similarity {score:.3f}"
                  f"   -> said {predicted}")
    if not mistakes:
        print("  none")

    thresholds = [round(float(t), 2) for t in np.arange(0.10, 0.801, 0.02)]
    sweep = [(t, evaluate(rows, t)) for t in thresholds]
    print("\n=== Threshold sweep ===")
    print("  thr | known ok | wrong person | false reject | stranger ok | false accept | accuracy")
    for t, c in sweep[::2]:
        print(f"  {t:.2f} | {c['known_ok']:8d} | {c['wrong_person']:12d} | "
              f"{c['false_reject']:12d} | {c['unknown_ok']:11d} | {c['false_accept']:12d} | "
              f"{100 * c['accuracy']:6.0f}%")

    best = max(c["accuracy"] for _, c in sweep)
    plateau = [t for t, c in sweep if c["accuracy"] == best]
    if len(plateau) == len(sweep):
        print(f"\nAccuracy is {100 * best:.0f}% at every threshold, so this test set cannot "
              f"choose one. Check the mistakes above and add more varied photos.")
    else:
        safe = [t for t in plateau if next(c for tt, c in sweep if tt == t)["false_accept"] == 0]
        pick = (safe or plateau)[len(safe or plateau) // 2]
        print(f"\nBest accuracy {100 * best:.0f}% for thresholds {plateau[0]:.2f}-{plateau[-1]:.2f}."
              f"  Suggested: {pick:.2f}"
              + ("  (no strangers accepted)" if safe else "  (warning: some strangers accepted)"))
    if len(rows) < 20:
        print("Note: fewer than 20 test photos - treat the threshold as a rough guide.")
    print(f"Per-photo scores saved to {args.csv}")


if __name__ == "__main__":
    main()
