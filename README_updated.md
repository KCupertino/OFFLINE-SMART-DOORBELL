# An Intelligent but Offline Smart Doorbell
ECE 635 course project: Athiniraj Karthigairaj and Kyle Cupertino

An offline smart doorbell that runs entirely on a Raspberry Pi 4 with a USB camera. It detects a face, decides whether the visitor is **Known** (with a name) or **Unknown**, saves an annotated photo, and logs the result to a CSV file. No cloud service or internet connection is used at any point.

## Status
The system is complete and runs on the Raspberry Pi 4.

| Requirement | Status |
| --- | --- |
| Detect a person and capture an image | Done. An annotated full-resolution JPEG is saved for each event |
| Run inference on the edge device | Done. Both models run locally on the Pi |
| Identify known and unknown people | Done. Face embeddings are compared with stored embeddings |
| Display or log the result | Done. Terminal output plus a CSV log (the optional alert is a log file, not a phone notification) |
| Offline operation | Verified by running the doorbell inside a network-less sandbox (see [Offline check](#offline-check)) |
| Code and final demonstration | Done |
| Optional fun feature (delivery person) | Not built |

## How it works
```
USB camera -> capture frame -> detect faces (YuNet) -> align and crop face
 -> 128-number embedding (SFace) -> compare with stored embeddings
 -> Known / Unknown -> save snapshot + write log row
```

1. A frame is read from the USB camera (1280x720, MJPEG).
2. A copy no wider than 640 px is made, and **YuNet** (`cv2.FaceDetectorYN`) finds faces on that copy (score threshold 0.8).
3. Boxes and landmarks are scaled back to full resolution. Each face is aligned and cropped from the full-resolution frame, and **SFace** (`cv2.FaceRecognizerSF`) turns it into a 128-number embedding.
4. Each embedding is compared by cosine similarity with every stored sample. Each person's best score is kept. A score of 0.5 or more is Known (that person's name), and anything lower is Unknown.
5. The largest face in the frame is treated as the visitor, because the closest person at a door has the biggest face.
6. The same result must hold for 3 frames in a row before an event fires. The door state clears after 3 seconds with no face, so one visit gives one event, and a change from Unknown to Known gives a new event.
7. On an event, an annotated JPEG is saved and one row is appended to the CSV log.

Both models are pretrained and used unchanged. Nothing was trained or fine-tuned. Adding a person needs no retraining: enrollment only stores embeddings.

| Model | File | Size |
| --- | --- | --- |
| YuNet face detector | `face_detection_yunet_2023mar.onnx` | about 0.23 MB |
| SFace face recognizer | `face_recognition_sface_2021dec.onnx` | about 38.7 MB |

## Hardware and software
- Raspberry Pi 4 Model B, Raspberry Pi OS
- Innomaker U20CAM-1080P USB (UVC) camera
- Python 3 and OpenCV (`opencv-python-headless==4.12.0.88`)

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-pi.txt
python download_models.py
```
The Pi has no real-time clock, so set the time before a demo: `sudo date -s "YYYY-MM-DD HH:MM"`.

## Usage
Check the camera:
```
python camera_test.py --list
python camera_test.py --source /dev/video0 --cam-size 1280x720 --headless
```

Enroll a person (over SSH, use `--auto`; it takes a sample every 2.5 seconds). Add `--append` to add samples to someone already enrolled:
```
python enroll_face.py --name <name> --samples 5 --auto --source /dev/video0 --cam-size 1280x720
```

Run the doorbell:
```
python smart_doorbell.py --source /dev/video0 --cam-size 1280x720 --headless
```

Outputs are written under `private_data/`:
- `private_data/captures/<date>_<time>_<name|unknown>.jpg`: annotated snapshot per event.
- `private_data/doorbell_log.csv`: columns `timestamp,result,person,similarity,faces_in_frame,snapshot`. Each row is flushed to disk as it is written.
- `private_data/faces/<name>.npy`: stored embeddings for each enrolled person.

## Code
| File | Purpose |
| --- | --- |
| `doorbell_common.py` | Shared code: model loading, detection, embedding, matching, drawing and camera handling. Every other tool imports it, so each test runs the same pipeline as the doorbell |
| `smart_doorbell.py` | The doorbell loop: smoothing logic, snapshot and log output |
| `enroll_face.py` | Enroll a person from the camera or a folder of photos (`--photos`) |
| `download_models.py` | Downloads the two ONNX model files |
| `camera_test.py` | Lists cameras and checks that frames arrive |
| `performance_test.py` | Measures FPS, detection and recognition time, memory and temperature |
| `evaluate_threshold.py` | Sweeps the match threshold over folders of test photos |
| `capture_test_photos.py` | Takes timed test photos from the camera |
| `requirements-pi.txt` | Python dependency pin |

## Results
All results were measured on the Raspberry Pi 4, with 2 enrolled people (10 embeddings) and 30-second runs. No CPU throttling was reported in any run.

### Speed
| Run | FPS | Detection | Recognition (per face) |
| --- | --- | --- | --- |
| 720p, person standing still (detected at 640x360) | 6.92 | 59.23 ms | 67.34 ms |
| 720p, person moving | 7.59 | 59.28 ms | 66.64 ms |
| 480p, person standing still (detected at 640x480) | 6.82 | 72.53 ms | 66.16 ms |

- Detecting on the 640x360 image took 18.3% less time than on 640x480.
- The moving run is faster only because 38 of its 228 frames had no face, and frames without a face skip recognition. It is not a like-for-like comparison.
- Peak memory was about 172 MB, and the CPU temperature reached at most 50.6 C.

### Accuracy (small test, photos taken with the Pi camera)
- First test, with two people enrolled: 22 of 23 photos of known people were recognized at threshold 0.5. The one miss scored 0.381.
- Second test, with one of those people removed from enrollment and their photos used as the stranger: 11 of 11 photos of the remaining enrolled person were recognized (lowest score 0.55, mean 0.64), and 12 of 12 stranger photos were rejected (highest score 0.36, mean 0.18). Every threshold from 0.38 to 0.54 gave 100% on this set, so 0.5 was kept.
- This test is small: one stranger, about 35 photos, one lighting condition. Low light, glasses and photo spoofing were not tested.

### Offline check
The doorbell was run inside a network-less sandbox, which removes every network interface from the process:
```
sudo unshare -n -- sudo -u "$USER" "$(which python)" smart_doorbell.py --source /dev/video0 --cam-size 1280x720 --headless
```
It still detected and labeled faces, so inference does not need a network. The sandbox itself can be checked with `sudo unshare -n -- sh -c 'ip -br addr; ping -c 1 -W 2 8.8.8.8'`, which shows no address and a failed ping. Having the Pi connected over Ethernet to a laptop for SSH does not by itself prove offline operation, which is why the sandbox is used.

## Testing tools
Speed:
```
python performance_test.py --seconds 30 --label <name> --source /dev/video0 --cam-size 1280x720 --headless
```
This writes `performance_results_<name>.md`. Check throttling with `vcgencmd get_throttled` (`0x0` means none).

Accuracy: take photos into one folder per enrolled person, plus `test_photos/unknown` for people who are not enrolled (folders that match neither are skipped), then sweep the threshold:
```
python capture_test_photos.py test_photos/<name> --count 12 --source /dev/video0 --cam-size 1280x720
python evaluate_threshold.py test_photos
```

## Design decisions and trade-offs
- **OpenCV with ONNX models instead of TensorFlow Lite.** The course allows any model, and OpenCV runs both models, reads the camera and draws in one package. This avoids a second runtime and the pre- and post-processing code a raw TFLite model would need.
- **Detect on a reduced copy, recognize from full resolution.** Detection time grows with image size, while recognition needs the detail in the full frame. The cost is that a very small or faraway face may be missed. We did not measure the maximum working distance.
- **Best stored sample per person instead of an average.** It handles head turns. The risk is one poor sample, so enrollment requires exactly one clear face.
- **Threshold 0.5 and 3 stable frames.** This is stricter than the 0.363 in OpenCV's own SFace example, which gives fewer false accepts at the cost of some false rejects and about half a second of delay.
- **USB camera with MJPEG.** It avoids any network dependence. Raw 720p video would be about 55 MB/s, more than USB 2.0 can practically carry.

## Limitations
- The accuracy test is small (one stranger, one lighting condition).
- There is no liveness check, so a photo of a known person could be accepted.
- Only the largest face decides the event when several people are in view.
- Low light, glasses and distance limits were not tested.
- Recognition runs on every frame that contains a face. Recognizing only when a new face appears would be the first speed-up.

## Privacy
All processing happens on the device. The `private_data/` folder holds biometric data (face embeddings) and visitor photos, so it must not be committed to Git. Keep `private_data/`, `models/`, `.venv/` and any test photo folders in `.gitignore`.

## What was completed
- A laptop prototype of the detection and recognition pipeline, and the model download script.
- Multi-person enrollment with stored embeddings, and the Known / Unknown decision.
- The embedded system on the Raspberry Pi: shared modules, event logic (smoothing, one event per visit), annotated snapshots and CSV logging.
- USB camera and Pi networking setup, including MJPEG capture at 720p.
- Evaluation tools, and validation on the Pi: speed, a small accuracy test and the offline check.
- Documentation and the final demonstration.

## Project timeline
| Phase | Status |
| --- | --- |
| 1. Research and setup | Done: models researched, Pi and camera set up |
| 2. Face / person detection | Done: YuNet on camera frames |
| 3. Known person recognition | Done: stored embeddings, Known / Unknown decision |
| 4. Edge deployment | Done: runs on the Pi at about 7 FPS, tested with different people |
| 5. Final demo | Done: presented on the Raspberry Pi |

## References
1. Howard, A. G., et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," 2017. https://arxiv.org/abs/1704.04861
2. OpenCV Zoo, SFace and YuNet model documentation. https://github.com/opencv/opencv_zoo
