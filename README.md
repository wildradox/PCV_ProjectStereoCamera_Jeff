# StereoMeasure - Subject and Object Size Measurement with a Stereo Camera

A computer vision program that measures the **real-world size (in centimeters)** of a person and of an object they are holding, using a video recorded by a **self-calibrated stereo camera rig**. Built with **Python**, **OpenCV**, and **NumPy** only.

---

## Table of Contents
1. [Project Description](#project-description)
2. [Hardware Setup](#hardware-setup)
3. [Workflow & Interaction](#workflow--interaction)
4. [How to Run the Project](#how-to-run-the-project)
5. [Repeating the Experiment Without Re-queuing for the Camera](#repeating-the-experiment-without-re-queuing-for-the-camera)
6. [Project Structure](#project-structure)
7. [Theory: How Stereo Measurement Works](#theory-how-stereo-measurement-works)
8. [Output](#output)
9. [Results & Evaluation](#results--evaluation)
10. [Discussion](#discussion)
11. [Limitations](#limitations)
12. [Troubleshooting](#troubleshooting)

---

## Project Description
**StereoMeasure** takes a side-by-side stereo video (left | right, 3840x1080) in which a person stands in front of the camera holding one object, and reports:

* **Subject:** the height of the person.
* **Held object:** length, width, and height (as far as the camera can see).
* **Distance:** the distance from the camera to the person and to the object.

What makes this project unique is that nothing is taken from a camera vendor: the camera rig is **calibrated by ourselves with a chessboard**, the images are **rectified** from that calibration, and every centimeter in the final result comes from **disparity and triangulation**, not from a pixel-to-cm guess. The result is then compared against manual measurements (ground truth) to evaluate the error.

Project constraints:
* Camera: a stereo rig made of two USB cameras (device indices 1 and 2 on the recording laptop), mounted rigidly side by side and merged into one side-by-side frame by `camera.py`.
* Calibration: done by ourselves using a chessboard (10x7 squares, 9x6 inner corners, **25 mm per square**).
* Video: recorded by ourselves, holding one object whose real size can be measured.
* Libraries: OpenCV and NumPy only (plus Python standard modules).
* Input: video, not photos.

---

## Hardware Setup

| Item | Value |
|------|-------|
| Cameras | Two separate USB cameras (both can deliver up to 3840x2160, but are operated at 1920x1080) |
| Device indices | 1 = left, 2 = right (`DUAL_INDICES` in `camera.py`). If the sides are swapped, `calibrate.py` detects it and stores `swap = 1` |
| Per-camera mode | 1920x1080, MJPG, 30 fps requested |
| Merged frame | 3840x1080 (`np.hstack` of left and right) |
| Baseline | about 10.9 cm (measured by calibration, see Results) |
| Mounting | Both cameras fixed on one rigid bar. **Any movement after calibration invalidates it** |
| Focus | Autofocus is switched off by the code (best effort). Do not change focus or zoom during a session |
| USB | Two different USB ports, directly on the laptop (no hub). Close Zoom, OBS, and the Camera app |
| Synchronization | **None in hardware.** `camera.py` calls `grab()` on both cameras first and then `retrieve()`, which keeps the time difference small, but the subject must stand still |

---

## Workflow & Interaction
The project is split into small scripts, one per task. All of them share the settings in `utils.py` and are run in this order:

1. **Capture Calibration Images** (`capture_calib.py`)
   * Hold the chessboard with both hands in front of the camera and stay still for a moment.
   * The program saves a pair automatically when the board is detected in the left AND right image, is still, and is in a different pose from the last saved pair.
   * On-screen hints ("Saran") tell which positions and tilts are still missing.
   * Press **`SPACE`** to force a save (manual mode), **`Q`** to finish.
2. **Calibrate** (`calibrate.py`)
   * Calibrates the left camera, the right camera, then the stereo pair, and computes the rectification. Result is saved to `calib.npz`.
3. **Record Video** (`record_video.py`)
   * Stand upright in the center, **head to feet inside the rectified image**, with a plain background. The required distance depends on the rectified focal length (see [Error Propagation and Field of View](#7-error-propagation-and-field-of-view)). With the current calibration (`--alpha 0`) this means about 3.3 - 3.5 m for a 170 cm person.
   * Stand still. Hold the object in front of the chest, longest side facing the camera, not covered by the hand.
   * Press **`Q`** to stop the recording early.
4. **Rectification Proof** (`rectify_demo.py`)
   * Shows that the same point lies on the same row in both images.
5. **Measure** (`measure.py`)
   * Draw a box (ROI) around the person (head to feet), then around the object, on the first frame.
   * **`SPACE`** = pause, **`S`** = screenshot, **`Q`** = quit.
   * A **"Tuning SGBM"** window provides trackbars to change the disparity parameters in real time.
   * `--manual` mode lets you click points by hand if automatic segmentation fails.
6. **Evaluate** (`evaluate.py`)
   * Compares the program result with the real size written in `ground_truth.json`.

> Important: after calibration starts, do **not** change the focus, zoom, resolution, or position of either camera until the video is recorded. Any change invalidates the calibration.

---

## How to Run the Project

### Prerequisites
Make sure you have **Python 3.8+** installed. You will need:
* `opencv-python` (video capture, calibration, rectification, disparity)
* `numpy` (matrix and mathematical operations)

### Installation Steps
1. Download or clone the repository containing all scripts.
2. Open a terminal inside the project directory. Keep the project folder outside cloud-synced folders (for example `C:\stereo`), because writing large videos into a synced folder can slow down recording.
3. Install the dependencies:
   ```bash
   pip install opencv-python numpy
   ```
4. Make sure `utils.py` is in the same folder as the other scripts.
5. Measure one printed square with a ruler. If it is not 25 mm, edit `SQUARE_SIZE_MM` in `utils.py`.

### Running Step by Step
Run every script **from the terminal with its arguments**. The Run/Debug button of an editor passes no arguments, and `measure.py` requires `--video`.

```bash
# 1. Capture chessboard pairs (aim for 25-30 pairs, varied position, distance, and tilt)
python capture_calib.py

# 2. Calibrate (target: all RMS < 0.5 px; 0.5-1.0 is usable; > 1.0 means redo step 1)
#    --alpha 1.0 keeps more of the field of view (recommended, see Error Propagation)
python calibrate.py --alpha 1.0

# 3. Record the measurement video
python record_video.py --duration 15 --countdown 5 --out video_stereo.mp4

# 4. Rectification proof
python rectify_demo.py --video video_stereo.mp4 --frame 60

# 5. Measure
python measure.py --video video_stereo.mp4

# 6. Evaluate (fill ground_truth.json first)
python evaluate.py
```

### Useful Options
```bash
python capture_calib.py --manual                 # save only when SPACE is pressed
python capture_calib.py --video recording.mp4    # capture from a video file instead of the cameras
python calibrate.py --alpha 1.0                  # keep the full field of view (black borders)
python calibrate.py --full-distortion            # free k3, for very wide lenses
python measure.py --video video_stereo.mp4 --scale 1.0   # full resolution, slower, more accurate
python measure.py --video video_stereo.mp4 --manual      # click points manually
python measure.py --video video_stereo.mp4 --person-roi 300,40,260,480 --object-roi 420,200,60,120 --no-show
```

The camera source defaults to `auto`, which opens the two cameras listed in `DUAL_INDICES` (`camera.py`). To use other indices, edit `DUAL_INDICES`. `--source 1` opens a single camera that already outputs a side-by-side frame.

### Ground Truth Format
`ground_truth.json` (all in cm). **Delete every line you do not have a valid real value for**, because `evaluate.py` compares each key it finds. For a recording without a held object, keep only the person keys.

```json
{
  "tinggi_orang": 170.0,
  "panjang_obj": 25.0,
  "lebar_obj": 7.0,
  "tinggi_obj": 25.0,
  "jarak_orang": 200.0,
  "jarak_obj": 180.0
}
```

---

## Repeating the Experiment Without Re-queuing for the Camera
The camera is shared, so all steps that need it must be finished in **one session**. The rule: test everything at home, do every camera step in one sitting, check each result before moving on, and release the camera only after all checkpoints pass.

### Before the session (at home)
1. Run `rectify_demo.py`, `measure.py`, and `evaluate.py` on the existing `calib.npz` and videos. Fix every error now.
2. Measure one printed chessboard square with a ruler and set `SQUARE_SIZE_MM`.
3. Prepare: a flat and rigid chessboard, a tape measure, masking tape to mark floor distances, a rigid bar for the two cameras, an object whose length, width, and height are measured, and a USB drive.

### During the session

| # | Step | Command | Checkpoint (must pass before continuing) |
|---|------|---------|-------------------------------------------|
| 1 | Mount cameras, as parallel as possible, and measure lens-to-lens distance with a ruler | - | Distance written down. Cameras are not touched again |
| 2 | Test both cameras | `python capture_calib.py --manual` | Two sharp images, no focus hunting |
| 3 | Capture calibration pairs | `python capture_calib.py` | At least 25 pairs, all pose hints satisfied |
| 4 | Calibrate | `python calibrate.py --alpha 1.0` | RMS < 0.5 px (max 1.0), at least 20 pairs used, mean row difference < 0.5 px, baseline within 5 mm of the ruler, no zoom warning |
| 5 | Measure ground truth with the tape measure | - | `ground_truth.json` filled (person height, object sizes, distances) |
| 6 | Test recording | `python record_video.py --duration 3 --countdown 3 --out test.mp4`, then `python rectify_demo.py --video test.mp4 --frame 30` | Head and feet are fully inside the rectified image |
| 7 | Real recordings, at least 3 takes with different file names | `python record_video.py --duration 15 --countdown 5 --out take1.mp4` | Person completely still, no frame read errors |
| 8 | Validate on site | `rectify_demo.py`, `measure.py`, `evaluate.py` on `take1.mp4` | Median row difference < 1 px, plausible sizes |

If any checkpoint fails, repeat that step immediately while the cameras are still mounted.

### After the session
Back up `calib.npz`, `calib_images/`, all videos, `ground_truth.json`, `rectified_proof.png`, `before_rectification.png`, `hasil_evaluasi.txt`, and the terminal output of `calibrate.py`.

---

## Project Structure
```
.
├── utils.py            # shared configuration and helper functions
├── camera.py           # opens the two USB cameras (or one side-by-side camera) as one frame
├── cek_kamera.py       # optional helper: lists the resolution each camera index delivers and saves a snapshot
├── capture_calib.py    # capture chessboard image pairs (auto mode)
├── calibrate.py        # left, right, stereo calibration and stereoRectify
├── record_video.py     # record side-by-side stereo video
├── rectify_demo.py     # rectification proof
├── measure.py          # disparity, distance, and measurement
├── evaluate.py         # comparison with ground truth
├── ground_truth.json   # real sizes measured manually (cm)
├── calib_images/
│   ├── left/
│   └── right/
└── calib.npz           # output of calibrate.py
```

---

## Theory: How Stereo Measurement Works

The pipeline connects low-level camera geometry with high-level measurement logic. Here is the technical breakdown:

### 1. Pinhole Camera Model & Calibration
* **The Theory:** A 3D point (X, Y, Z) in camera coordinates is projected to a pixel (u, v) through the intrinsic matrix K:

  ```
  s * [u, v, 1]^T = K * [X, Y, Z]^T

  K = | fx  0  cx |
      |  0 fy  cy |
      |  0  0   1 |
  ```
  `fx, fy` are the focal lengths in pixels and `(cx, cy)` is the optical center. Real lenses also add distortion, modeled by radial coefficients `k1, k2, k3` and tangential coefficients `p1, p2`.
* **Implementation:** The 3D corner positions of the chessboard are known from the square size (25 mm, plane Z = 0). The 2D corners are detected with `cv2.findChessboardCorners` and refined with `cv2.cornerSubPix`. `cv2.calibrateCamera` then minimizes the **reprojection error** (distance between detected corners and corners re-projected by the model). The RMS of this error is the quality score. `k3` is fixed by default (`CALIB_FIX_K3`) because with only 20-30 images it tends to overfit and bends the image borders.

### 2. Stereo Calibration
* **The Theory:** The pose of the right camera relative to the left camera is described by a rotation R and a translation T:

  ```
  X_right = R * X_left + T
  ```
  The norm of T is the **baseline** B (distance between the two lens centers).
* **Implementation:** `cv2.stereoCalibrate` estimates R and T from the same chessboard pairs, with `CALIB_FIX_INTRINSIC` so the intrinsics of each camera (already well estimated from many images) are not disturbed. Since the squares are in mm, T is in mm. If the left and right sides are swapped (T[0] > 0), `calibrate.py` swaps them automatically and stores `swap = 1`.

### 3. Rectification & Epipolar Geometry
* **The Theory:** A point in the left image corresponds to a point on a line (the epipolar line) in the right image. For cameras that are not perfectly aligned, this line is tilted, so the search for correspondence is 2D and expensive. Rectification rotates both views so that their image planes become parallel and coplanar, which makes every epipolar line **horizontal**. The same physical point then lies on the **same row (y)** in both images, and matching only needs a 1D search along that row.
* **Implementation:** `cv2.stereoRectify` returns R1, R2, P1, P2, and Q. `cv2.initUndistortRectifyMap` and `cv2.remap` warp every frame. The proof is quantitative:
  * `calibrate.py`: row difference of the chessboard corners after rectification.
  * `rectify_demo.py`: left-right ORB feature matching, then the median of `|y_left - y_right|` before vs after rectification (target: below 1 px after). Green horizontal lines every 40 px are drawn for visual proof.
* **Side effect:** when the two cameras are toed in, rectification rotates the views back to parallel, which crops the image and increases the focal length. `--alpha 0` crops every invalid pixel (largest zoom), `--alpha 1.0` keeps every pixel (smallest zoom, black borders).

### 4. Disparity (Stereo Matching)
* **The Theory:** After rectification, the same 3D point appears at `(x_L, y)` in the left image and `(x_R, y)` in the right image. The difference is the disparity:

  ```
  d = x_L - x_R
  ```
  Near objects have large disparity, far objects have small disparity.
* **Implementation:** `cv2.StereoSGBM` (Semi-Global Block Matching) matches blocks along each row and adds smoothness penalties (P1, P2) so neighboring pixels get consistent disparity. Main parameters are `numDisparities`, `blockSize`, `uniquenessRatio`, and `speckleWindowSize`. The result is smoothed with a median blur.

### 5. Disparity to Distance and 3D Coordinates
* **The Theory:** From similar triangles in a parallel stereo setup:

  ```
  Z = f * B / d
  X = (x - cx) * Z / f
  Y = (y - cy) * Z / f
  ```
  `Z` is the distance to the camera, `f` is the focal length after rectification (pixels), `B` is the baseline, and `d` is the disparity.
* **Implementation:** The matrix Q from `stereoRectify` and `cv2.reprojectImageTo3D` convert the disparity map into an (X, Y, Z) map for every pixel (in mm, then converted to cm).

### 6. Real-World Measurement
* **The Theory:** Since every pixel now has a 3D coordinate in cm, a physical size is simply the Euclidean distance between two 3D points:

  ```
  length = sqrt( (X1-X2)^2 + (Y1-Y2)^2 + (Z1-Z2)^2 )
  ```
  Using 3D distance (instead of raw pixel differences) makes the result independent of how far the subject stands from the camera.
* **Implementation:**
  * **Person height:** the person is segmented as the pixels at the same depth as the body (a band of about +-45 cm). The floor plane is estimated with **RANSAC** and removed, and the largest connected component is kept. Height is the 3D distance from the top of the head to the floor plane. If the head or feet are cut off by the frame, that frame is flagged and its height is not recorded.
  * **Object size:** `cv2.grabCut` on the first frame builds an HSV color histogram of the object. On each frame, color similarity is combined with a depth band (+-10 cm) around the previous object position. Length (longest side), width (shortest side), and height (vertical size) are computed from the object mask as 3D distances.
  * **Stabilization:** points are taken as the median of a small patch to resist noise. Per-frame results are summarized as median, mean, and standard deviation after outliers are removed with the **IQR rule**.

### 7. Error Propagation and Field of View
* **Depth error.** Differentiating `Z = f * B / d` with respect to `d`:

  ```
  dZ = Z^2 / (f * B) * dd
  ```
  Depth error grows **quadratically** with distance. A half-pixel disparity error at 3.4 m is far more damaging than at 1.5 m. The program warns above 300 cm (the limit is set in `utils.py`).
* **Field of view.** The rectified image has the same size as the camera image (1920x1080), but a larger focal length `f_rect`. The height that fits in the image at distance Z is:

  ```
  visible height = (image height / f_rect) * Z = (1080 / f_rect) * Z
  ```
  For this rig with `--alpha 0` (`f_rect` = 2003 px) the visible height is only about 0.54 x Z:

  | Distance Z | Visible height | Depth error per 1 px of disparity |
  |------------|----------------|-----------------------------------|
  | 1.5 m | 0.81 m | about 1.0 cm |
  | 2.0 m | 1.08 m | about 1.8 cm |
  | 2.5 m | 1.35 m | about 2.9 cm |
  | 3.0 m | 1.62 m | about 4.1 cm |
  | 3.5 m | 1.89 m | about 5.6 cm |

  (computed with f = 2003 px and B = 108.73 mm; the principal point is close to the image center vertically.)

  This is the core trade-off of the experiment: standing **closer** gives smaller depth error, but a full-body person (about 170 cm, plus margin) only fits at about **3.3 - 3.5 m**. Options: record the height test at that distance, and/or recalibrate with `--alpha 1.0` (no new capture needed) to widen the field of view at the cost of black borders. Measuring the object and the distance does not need the full body, so those can be recorded closer (for example 2.0 m and 2.5 m).
* **Other error sources:**

  | Source | Explanation |
  |--------|-------------|
  | Calibration scale | `SQUARE_SIZE_MM` differs from the printed square, so every size is off in the same direction |
  | Calibration quality | High RMS, or too little pose variation |
  | Camera synchronization | The two USB cameras are not hardware-synchronized. Any motion between the left and right frame changes the disparity |
  | Disparity noise | Plain textureless surfaces, poor lighting |
  | Segmentation | Mask edge off by 1-2 px, object covered by the hand, black hair with no disparity |
  | Working resolution | Measurement runs on a downscaled image for speed (use `--scale 1.0` for higher accuracy) |

### 8. Software Architecture
* **Camera Opening (`camera.py`):**
  * The default mode (`auto`) opens the two USB cameras in `DUAL_INDICES` (1 and 2), each at 1920x1080 with MJPG, autofocus off, and a one-frame buffer. `DualCamera.read()` grabs both cameras first and retrieves the frames afterwards, then stacks them into one 3840x1080 frame.
  * If the dual rig cannot be opened, it falls back to searching indices 0 - 3 for a single camera that outputs a side-by-side frame. A video file path is also accepted.
  * Backends (DSHOW, MSMF, V4L2) are tried per platform. MJPG is requested because raw formats are often limited to a very low fps at high resolution.
* **Shared Configuration (`utils.py`):**
  * Chessboard size, square size, default folders, and the reliable distance limit live in one file, so changing a value there updates every script.
* **Quality Gates:**
  * `calibrate.py` automatically discards image pairs with high per-image error (at most 30% of the pairs), and every stage prints a quality rating so a bad calibration is caught before it ruins the measurement.

---

## Output

| File | Produced by | Content |
|------|-------------|---------|
| `calib_images/left`, `calib_images/right` | `capture_calib.py` | Chessboard image pairs |
| `calib.npz` | `calibrate.py` | K, distortion, R, T, E, F, R1, R2, P1, P2, Q, ROI, RMS, baseline |
| `video_stereo.mp4` | `record_video.py` | Side-by-side stereo video |
| `rectified_proof.png` | `rectify_demo.py` | Left and right after rectification with green horizontal lines every 40 px |
| `before_rectification.png` | `rectify_demo.py` | Comparison before rectification |
| `output_measured.mp4` | `measure.py` | Video annotated with sizes and distances |
| `hasil_pengukuran.csv` | `measure.py` | Per-frame measurement results |
| `hasil_evaluasi.txt` | `evaluate.py` | Comparison table and automatic error-source analysis |

Example of the `evaluate.py` output format (error = estimate - real, relative error = error / real x 100%):
```
Measure         Estimate     Real   Abs err   Rel err     Std  n valid
                    (cm)     (cm)      (cm)       (%)    (cm)
--------------------------------------------------------------------
tinggi_orang          ...      ...       ...       ...     ...      ...
panjang_obj           ...      ...       ...       ...     ...      ...
lebar_obj             ...      ...       ...       ...     ...      ...
tinggi_obj            ...      ...       ...       ...     ...      ...
jarak_orang           ...      ...       ...       ...     ...      ...
jarak_obj             ...      ...       ...       ...     ...      ...
```

---

## Results & Evaluation

This section reports **Experiment 1**, the first full run of the pipeline, and prepares the tables for **Experiment 2**. Items marked TBD are filled in after the next recording session.

### Experiment 1 Summary

| Item | Value |
|------|-------|
| Input | Stereo video, side-by-side (left \| right), indoor lab |
| Processed frames | 76 frames (frame 15 to 165, every 2nd frame) |
| Output video | `output_measured.mp4` (1920x540: annotated left view + disparity map) |
| Output data | `hasil_pengukuran.csv` |
| Status | Pipeline runs end to end. Calibration and rectification are good, measurement values are **not accurate yet** |

### Calibration Results

| Parameter | Value |
|-----------|-------|
| RMS left camera | 0.331 px |
| RMS right camera | 0.332 px |
| RMS stereo | 0.531 px |
| Baseline | 108.73 mm = 10.87 cm |
| Lens-to-lens distance measured with a ruler | TBD |
| Translation T (mm) | (-108.319, -1.085, 9.349) |
| Focal length left (original) | fx 1569.5 px, fy 1563.2 px |
| Focal length right (original) | fx 1585.6 px, fy 1576.7 px |
| Principal point left | (1030.0, 539.3) |
| Principal point right | (1075.2, 556.0) |
| Focal length after rectification (`--alpha 0`) | 2003.0 px |
| Row difference of corners after rectification | mean 0.508 px, max 2.400 px |
| Left/right swap | no |
| Pairs captured / used | 31 captured, all detected in both images; 26 used (5 pairs with per-image error above 1.0 px were discarded automatically: pair_0001, 0013, 0024, 0028, 0030) |

Rotation of the right camera relative to the left (from R): about **7.0 degrees** around the vertical axis (cameras toed in) and about **3.3 degrees** around the horizontal axis, with almost no roll. Rating from `calibrate.py`: **sufficient** (worst RMS 0.531 px, in the 0.5 - 1.0 px range). The two single-camera RMS values (0.33 px) are good, while the stereo RMS is slightly above the 0.5 px target. The principal points are 70 px (left) and 115 px (right) to the right of the image center (960 px), which is plausible for low-cost USB cameras and is handled by the calibrated K.

Three points worth noting:

* **Rectification zooms the image.** The focal length grows from 1569.5 px to 2003.0 px (about 28 percent), close to the 30 percent warning limit. With `--alpha 0` the borders are cropped, so the usable field of view shrinks (visible height is only about 0.54 x distance, see the Theory section). This is one reason the person does not fit in the rectified frame when standing close.
* **The baseline is short (10.87 cm).** A short baseline gives small disparity at long range, so depth is less accurate.
* **The cameras are toed in by about 7 degrees.** This is corrected by rectification but costs field of view. Mounting the cameras more parallel in the next session reduces the zoom.

Depth change caused by an error of 1 px in disparity, using f = 2003 px and B = 108.73 mm:

| Distance Z | Depth error per 1 px disparity |
|------------|--------------------------------|
| 1.5 m | about 1.0 cm |
| 2.0 m | about 1.8 cm |
| 2.5 m | about 2.9 cm |
| 3.4 m | about 5.3 cm |

### Rectification Proof

The rectified pair (`rectified_proof.png`) with green horizontal lines every 40 px shows that the same physical points lie on the same rows in both images. Visible examples: the glasses and eyes of the person, the shoulder badge, the laptop and chair on the left, and the edge of the cabinet on the right all sit on the same green lines in the left and right image. Qualitatively, rectification is **good**.

Quantitative check on the calibration chessboard corners: mean row difference **0.508 px**, maximum **2.400 px**.

| | Median of row difference (px) | Trimmed mean (px) |
|---|---|---|
| Before rectification (`rectify_demo.py`) | 74.65 | 72.18 |
| After rectification (`rectify_demo.py`) | 0.60 | 0.66 |

ORB feature matching between the left and right image (996 matches before, 1131 after) shows the median row difference dropping from **74.65 px to 0.60 px**, below the 1 px target. `rectify_demo.py` rates the rectification as good.

### Measurement Output (Experiment 1)

Summary of `hasil_pengukuran.csv` (median after IQR outlier removal, as in `evaluate.py`):

| Quantity | Median (cm) | Std (cm) | Valid frames | Remark |
|----------|-------------|----------|--------------|--------|
| Person height | 117.6 | 3.17 | 48 / 76 | Real height is 169 cm, so underestimated by 30 percent |
| Object length | 50.0 | 19.83 | 70 / 76 | Very unstable |
| Object width | 23.5 | 12.53 | 62 / 76 | Very unstable |
| Object height | 49.9 | 22.24 | 70 / 76 | Very unstable |
| Distance to person | 314.1 | 57.47 | 68 / 76 | The person walked toward the camera |
| Distance to object | 708.1 | 7.81 | 70 / 76 | Far larger than the person distance |

Frames flagged "head/feet cut off by the frame": 13 of 76 (frames 123 to 147).

Behavior over time:

| Frames | Observation |
|--------|-------------|
| 15 - 45 | Person at about 343 to 334 cm. Height stable at about 116 to 117 cm |
| 47 - 113 | Person moves from about 333 to 258 cm. Height jumps between 117 and 148 cm |
| 115 - 121 | Person at about 237 to 202 cm. Height drops from 110 to 100 cm |
| 123 - 147 | Person at about 189 to 237 cm. Head or feet leave the frame, height not recorded |
| 149 - 165 | Person measurement lost (one outlier of 30 cm at frame 149). Object values stay at about 690 cm |

### Comparison with Real Size (Experiment 1)

| Measure | Estimate (cm) | Real (cm) | Error (cm) | Error (%) |
|---------|---------------|-----------|------------|-----------|
| Person height | 117.6 | 169.0 | -51.4 | -30.4 |
| Object length | not valid | N/A | N/A | N/A |
| Object width | not valid | N/A | N/A | N/A |
| Object height | not valid | N/A | N/A | N/A |
| Distance to person | 314.1 (median) | not fixed | N/A | N/A |

The person height was measured manually as 169 cm. The video of Experiment 1 contains **no held object**, so the object rows have no ground truth and the object values in the CSV are not meaningful (the tracker locked onto a background region). In this clip the person **walked toward the camera**, so there is no single real distance to compare with (the program reports about 343 cm at the start and about 172 cm near the end).

> `ground_truth.json` for this clip must contain **only `tinggi_orang`** (169). If the object and distance keys are left in, `evaluate.py` also computes errors for them and any average over all rows becomes meaningless. Distance accuracy is evaluated separately on the recordings where the person stands still at 2.0 m and 2.5 m (Experiment 2).

### Experiment 2 (to be filled)

Planned recordings (person standing still, cameras not moved since calibration, distances marked on the floor and measured with a tape):

| Recording | Distance | Purpose | Valid outputs |
|-----------|----------|---------|----------------|
| 2A | 2.0 m and 2.5 m | Distance accuracy and object size (depth error is small) | Distance to person and object, object length/width/height. Person height is not valid with `--alpha 0` because head or feet leave the frame |
| 2B | 3.3 - 3.5 m (or closer with `--alpha 1.0` if the full body fits) | Person height | Person height |

Calibration of Experiment 2:

| Parameter | Value |
|-----------|-------|
| Pairs used | TBD |
| Left camera RMS (px) | TBD |
| Right camera RMS (px) | TBD |
| Stereo RMS (px) | TBD |
| Baseline (cm) / ruler (cm) | TBD / TBD |
| Focal length after rectification (px) | TBD |
| `--alpha` | TBD |

Rectification proof of Experiment 2:

| | Median (px) | Trimmed mean (px) |
|---|---|---|
| Before | TBD | TBD |
| After | TBD | TBD |

Comparison with real size:

| Measure | Distance | Estimate (cm) | Real (cm) | Error (cm) | Error (%) |
|---------|----------|---------------|-----------|------------|-----------|
| Person height | 2B | TBD | TBD | TBD | TBD |
| Object length | 2A | TBD | TBD | TBD | TBD |
| Object width | 2A | TBD | TBD | TBD | TBD |
| Object height | 2A | TBD | TBD | TBD | TBD |
| Distance to person | 2.0 m | TBD | TBD | TBD | TBD |
| Distance to person | 2.5 m | TBD | TBD | TBD | TBD |
| Distance to object | 2.0 m | TBD | TBD | TBD | TBD |
| Distance to object | 2.5 m | TBD | TBD | TBD | TBD |

---

## Discussion

Calibration and rectification are good, so the geometry is not the main source of error in Experiment 1. The unreliable values come from how the video was recorded and how the objects were segmented:

| Problem | Evidence | Effect |
|---------|----------|--------|
| No object in the video | Object distance about 700 cm while the person is at 170 - 340 cm. The object box sits on a seated person in the background | Object dimensions are meaningless |
| Distance too far for depth accuracy | Person starts at 343 cm. At this range 1 px of disparity error is about 5.4 cm of depth | Large depth error |
| Person does not fit the rectified field of view | Visible height is about 0.54 x Z, so a 169 cm person no longer fits closer than about 3.1 m. This is consistent with the height collapsing as the person approaches and with the 13 flagged frames | Few valid height frames, height underestimated |
| Incomplete person mask | Height 117 cm, large holes in the disparity on the dark jacket and trousers | Height underestimated |
| Walking clip, person turned sideways | Person walks toward the camera (343 to 172 cm) and is sideways at the start. The cameras are not hardware-synchronized and the recording rate is only about 10.5 fps | Height varies with pose and distance, few valid frames, disparity disturbed by motion |
| Untuned disparity | Holes and speckle in the disparity map | Unstable values |

Other likely contributors to the underestimated height: a wrong floor plane from RANSAC, and dark curly hair giving weak disparity at the top of the head.

**Conclusion of Experiment 1.** The calibration (RMS 0.33 / 0.33 / 0.53 px) and the rectification (median row difference 74.65 px down to 0.60 px) meet their targets. The measurement did not, because the experimental conditions (no object, moving person, distance and field of view mismatch) were wrong, not because the stereo geometry is wrong. These conditions are corrected in Experiment 2.

### Plan for Experiment 2

1. **Distance:** stand still at 2.0 m and 2.5 m, mark the spots on the floor, and measure the distances with a tape. Evaluate these still recordings with `measure.py` and `evaluate.py` against the tape distances.
2. **Full body in frame (height test):** the rectified field of view limits the height test to about 3.3 - 3.5 m with `--alpha 0`. Recalibrate with `--alpha 1.0` (the same calibration images can be reused) to keep more of the field of view, and check `rectified_proof.png` to confirm that head and feet are inside the frame.
3. **Record with the object:** Experiment 1 had no held object. Hold it in front of the chest, longest side facing the camera, not covered by the hand, textured, not shiny. Select the object ROI **on the object** at the first frame.
4. **Stand still:** upright, facing the camera, for at least 5 seconds. Because the cameras are not synchronized, any motion corrupts the disparity.
5. **Textured clothing and plain background:** avoid fully black clothes, keep at least 1 m clear behind the subject.
6. **Tune disparity:** use the "Tuning SGBM" trackbars until the person and object are filled in, then run `measure.py --scale 1.0` for the final result.
7. **Ground truth:** measure body height (state with or without shoes), object length, width, height, and distances right after recording, and fill in `ground_truth.json` (only the keys that apply to that recording) before running `evaluate.py`.
8. **Mounting:** mount the two cameras as parallel as possible to reduce the rectification zoom, and measure the lens-to-lens distance with a ruler to cross-check the baseline.
9. **Optional:** add 10 to 15 more calibration pairs to bring the stereo RMS below 0.5 px.

---

## Limitations
* The object is visible from one side only, so length, width, and height are the dimensions seen from the camera. The thickness behind the object cannot be measured.
* Accuracy drops at long distances (depth error grows with the square of the distance), while short distances do not fit a full-body person in the narrow rectified field of view.
* Completely plain surfaces are hard for the disparity algorithm to match.
* The video resolution must be the same as the resolution used during calibration.
* The two USB cameras are not hardware-synchronized, so the subject must stand still.
* The effective recording rate is about 10.5 fps (162 and 167 frames in about 15.7 s), limited by decoding two 1080p streams and writing a 3840x1080 video. `record_video.py` stores the fps it estimated before recording (about 26 - 30 fps) in the file header, so the saved video plays back about 2.5 to 3 times too fast. Each frame is still valid for measurement.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not found, or one of the two cameras cannot be opened | Close other apps using the camera (Zoom, OBS, Camera app), use two different USB ports without a hub, unplug and replug. Run `cek_kamera.py` to see which indices deliver which resolution |
| Wrong cameras are used (laptop webcam or virtual camera) | Edit `DUAL_INDICES` in `camera.py` |
| Resolution is not 3840x1080 | Check the USB cables and ports, and make sure both cameras support MJPG at 1920x1080 |
| `TypeError: open_camera() takes from 0 to 3 positional arguments but 4 were given` | `camera.py` is outdated. Use the version in which `open_camera`, `open_dual`, and `_open_one` accept an `fps` argument |
| `error: the following arguments are required: --video` | Run `python measure.py --video video_stereo.mp4` from the terminal. The editor's Run/Debug button passes no arguments |
| Calibration RMS above 1 px | Redo the capture: flatter board, sharper images, more pose variation |
| "Left/right swapped" warning | Handled automatically by `calibrate.py` (`swap` parameter) |
| Warning that rectification enlarges the image by more than 30% | Run `python calibrate.py --alpha 1.0`, and mount the cameras more parallel |
| Baseline does not match the ruler | Re-measure the printed square and fix `SQUARE_SIZE_MM` in `utils.py` |
| All sizes off in the same direction | Re-measure the printed square and fix `SQUARE_SIZE_MM` in `utils.py` |
| Person height collapses or frames are flagged when the person is close | Head or feet are outside the rectified frame. Stand farther back or use `--alpha 1.0`, and check `rectified_proof.png` |
| Saved video plays too fast | The fps in the file header is only an estimate (see Limitations). The per-frame measurement is not affected |
| Segmentation often fails | Use a plain background, enough light, or `--manual` |
| Noisy disparity | Wear textured clothes, add light, keep completely still, adjust the SGBM trackbars |
