"""Shared helpers for the offline smart doorbell scripts.

Camera sources understood everywhere (--source):
  0, 1, ...                          webcam / USB camera index
  /dev/video0                        a specific Linux camera device (best on a Raspberry Pi)
  clip.mp4                           video file (handy for testing)
  rtsp://USER:PASS@CAMERA_IP:554/..  network camera (RTSP)
If --source is not given, $DOORBELL_SOURCE is used when set, then $RTSP_URL, otherwise 0.
"""
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

# OpenCV reads this when it opens an RTSP stream. TCP is much more reliable than UDP over
# Wi-Fi. To try UDP instead: export OPENCV_FFMPEG_CAPTURE_OPTIONS='rtsp_transport;udp'
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402  (must come after the environment variable above)
import numpy as np  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DETECTOR_MODEL = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"
PRIVATE_DIR = BASE_DIR / "private_data"
FACES_DIR = PRIVATE_DIR / "faces"          # one <name>.npy per enrolled person
LEGACY_DB = PRIVATE_DIR / "known_face.npy"  # older single-person file, still loaded
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://")

CAMERA_HINT = (
    "Check the camera is plugged in and not in use by another program. On a Raspberry Pi run "
    "`python camera_test.py --list` (or `v4l2-ctl --list-devices`) to find the right device, "
    "then pass it as --source /dev/videoN. For a network camera, check the RTSP URL and that "
    "both devices are on the same network."
)


# --------------------------------------------------------------------------- small helpers
def redact(source):
    """Hide the user:password part of a URL so it is never printed or logged."""
    return re.sub(r"(://)[^/@\s]+@", r"\1***@", str(source))


def default_source():
    return os.environ.get("DOORBELL_SOURCE") or os.environ.get("RTSP_URL") or "0"


def parse_source(text):
    text = str(text).strip().strip("'\"")
    if text.lower().startswith("cam:"):  # accept the "cam:..." form used in earlier scripts
        text = text[4:]
    return int(text) if text.isdigit() else text


def parse_size(text):
    """'1280x720' -> (1280, 720); empty -> None."""
    if not text:
        return None
    match = re.fullmatch(r"(\d{3,4})\s*[xX]\s*(\d{3,4})", str(text).strip())
    if not match:
        raise SystemExit(f"--cam-size must look like 1280x720, not '{text}'")
    return int(match.group(1)), int(match.group(2))


def add_camera_args(ap):
    """The camera options shared by every script."""
    ap.add_argument("--source", default=default_source(),
                    help="camera: index (0), device (/dev/video0), video file or RTSP URL "
                         "(default: $DOORBELL_SOURCE, then $RTSP_URL, then 0)")
    ap.add_argument("--cam-size", help="USB camera resolution, e.g. 1280x720 (asks for MJPEG)")
    ap.add_argument("--cam-fps", type=float, help="USB camera frame rate, e.g. 30")


def open_camera(args):
    try:
        return FrameSource(args.source, parse_size(args.cam_size), args.cam_fps).start()
    except RuntimeError as err:
        raise SystemExit(f"{err}\n{CAMERA_HINT}")


def find_cameras(max_index=10):
    """Try camera numbers 0..max_index-1 and list the ones that deliver a frame."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass
    linux = sys.platform.startswith("linux")
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2 if linux else cv2.CAP_ANY)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok and frame is not None:
                name = f"/dev/video{index}" if linux else str(index)
                found.append((name, frame.shape[1], frame.shape[0]))
        finally:
            cap.release()
    return found


def has_display():
    """True when a window can probably be opened (always on Windows/macOS)."""
    if os.name == "nt" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def cpu_temp_c():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        return None


def pi_throttled():
    """Raspberry Pi only: '0x0' means no undervoltage/throttling has happened."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2).stdout.strip()
        return out.split("=")[-1] or None
    except Exception:
        return None


def device_model():
    try:
        return Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except Exception:
        return None


# --------------------------------------------------------------------------- models
def load_models(detect_score=0.8):
    for path in (DETECTOR_MODEL, RECOGNIZER_MODEL):
        if not path.is_file():
            raise SystemExit(f"Model file missing: {path}\nRun download_models.py first.")
        if path.stat().st_size < 20_000:
            raise SystemExit(f"{path.name} is only {path.stat().st_size} bytes - the download "
                             f"probably failed. Delete it and run download_models.py again.")
    detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320),
                                         detect_score, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
    return detector, recognizer


def detect_faces(detector, frame, max_width=640):
    """Detect on a downscaled copy (much faster on a Pi).

    Returns (faces, small_frame, scale). Face coordinates are in small_frame pixels; divide by
    `scale` to get coordinates in the original frame.
    """
    h, w = frame.shape[:2]
    small, scale = frame, 1.0
    if max_width and w > max_width:
        scale = max_width / w
        small = cv2.resize(frame, (max_width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    return ([] if faces is None else list(faces)), small, scale


def embed_face(recognizer, frame, face, scale=1.0):
    """128-d SFace embedding. Aligns on the ORIGINAL-resolution frame for best quality."""
    full = face.copy()
    full[:14] /= scale  # x, y, w, h and the 5 landmark points; column 14 is the score
    return recognizer.feature(recognizer.alignCrop(frame, full))


def largest_face(items, key=lambda f: f):
    return max(items, key=lambda it: key(it)[2] * key(it)[3])


# --------------------------------------------------------------------------- enrolled faces
def load_known_faces():
    """Return {name: array of shape (N, 128)} from private_data/faces/*.npy (+ legacy file)."""
    people = {}
    if LEGACY_DB.exists():
        people["known"] = np.atleast_2d(np.load(LEGACY_DB, allow_pickle=False)).astype(np.float32)
    if FACES_DIR.is_dir():
        for path in sorted(FACES_DIR.glob("*.npy")):
            people[path.stem] = np.atleast_2d(
                np.load(path, allow_pickle=False)).astype(np.float32)
    return people


def best_match(embedding, people):
    """Closest enrolled person by cosine similarity -> (name, similarity)."""
    e = np.asarray(embedding, dtype=np.float32).reshape(-1)
    e = e / (np.linalg.norm(e) + 1e-9)
    best_name, best = None, -1.0
    for name, samples in people.items():
        s = samples / (np.linalg.norm(samples, axis=1, keepdims=True) + 1e-9)
        score = float((s @ e).max())
        if score > best:
            best_name, best = name, score
    return best_name, best


def label_text(name):
    if name is None:
        return "Unknown"
    return "Known" if name == "known" else f"Known ({name})"


def draw_results(img, results, k=1.0):
    """Draw boxes + labels. `results` = [(face, name_or_None, score)]; k maps face coords to img."""
    size = max(1.0, img.shape[1] / 640)
    thick = max(2, int(round(size * 2)))
    for face, name, score in results:
        x, y, w, h = [int(round(v * k)) for v in face[:4]]
        color = (0, 255, 0) if name else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
        cv2.putText(img, f"{label_text(name)}: {score:.2f}", (x, max(int(24 * size), y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * size, color, thick)
    return img


# --------------------------------------------------------------------------- camera
class FrameSource:
    """Webcam, video file or network stream.

    Network streams (RTSP etc.) are read on a background thread that keeps ONLY the newest
    frame. If processing is slower than the camera, old frames are dropped instead of piling
    up as lag, and a dropped connection is reopened automatically.
    """

    def __init__(self, source, size=None, fps=None):
        self.source = parse_source(source)
        self.is_stream = (isinstance(self.source, str)
                          and self.source.lower().startswith(STREAM_PREFIXES))
        self.is_device = isinstance(self.source, int) or (
            isinstance(self.source, str) and self.source.startswith("/dev/video"))
        self.size, self.fps = size, fps
        self.cap = None
        self.finished = False  # a video file reached its end
        self.reconnects = 0
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._seen = 0
        self._stop = False
        self._thread = None

    def _open(self):
        if self.is_stream:
            try:  # time out instead of hanging forever if the camera disappears
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
            except (TypeError, AttributeError, cv2.error):
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        elif self.is_device:
            # V4L2 is the right backend for USB cameras on Linux (including the Raspberry Pi)
            backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
            target = self.source
            match = re.fullmatch(r"/dev/video(\d+)", str(target))
            if match:
                target = int(match.group(1))  # opening by number works on every OpenCV build
            cap = cv2.VideoCapture(target, backend)
            if self.size or self.fps:
                # USB cameras only offer high resolutions / frame rates as MJPEG, so ask for it
                # BEFORE the size, otherwise they fall back to a slow raw format.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if self.size:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            if self.fps:
                cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the picture current if processing is slow
        else:
            cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def start(self):
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open the camera: {redact(self.source)}")
        if self.is_stream:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()
        return self

    def frame_size(self):
        """(width, height) the camera reports, or (0, 0) if it does not say."""
        if self.cap is None:
            return (0, 0)
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def _reader(self):
        fails = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                fails = 0
                with self._cond:
                    self._frame, self._seq = frame, self._seq + 1
                    self._cond.notify_all()
                continue
            fails += 1
            if fails < 3:
                time.sleep(0.1)
                continue
            self.cap.release()  # stream dropped: wait a moment, then reconnect
            time.sleep(2.0)
            if self._stop:
                break
            self.cap = self._open()
            self.reconnects += 1
            fails = 0

    def read(self, timeout=5.0):
        """Newest frame not returned before, or None (timeout / end of file)."""
        if self.is_stream:
            with self._cond:
                if not self._cond.wait_for(lambda: self._seq != self._seen, timeout):
                    return None
                self._seen = self._seq
                return self._frame
        ok, frame = self.cap.read()
        if ok and frame is not None:
            return frame
        if not self.is_device:
            self.finished = True  # end of a video file
        else:
            time.sleep(0.05)
        return None

    def close(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self.cap is not None and (self._thread is None or not self._thread.is_alive()):
            self.cap.release()
