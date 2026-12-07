# StereoMeasure - Subject and Object Size Measurement with a Stereo Camera
A computer vision program that measures the **real-world size (in centimeters)** of a person and of an object they are holding, using a video recorded by a **self-calibrated stereo camera**. Built with **Python**, **OpenCV**, and **NumPy** only.

---

## Project Description
**StereoMeasure** takes a side-by-side stereo video (left | right, 3840x1080) in which a person stands in front of the camera holding one object, and reports:

* **Subject:** the height of the person.
* **Held object:** length, width, and height (as far as the camera can see).
* **Distance:** the distance from the camera to the person and to the object.

What makes this project unique is that nothing is taken from the camera vendor: the camera is **calibrated by ourselves with a chessboard**, the images are **rectified** from that calibration, and every centimeter in the final result comes from **disparity and triangulation**, not from a pixel-to-cm guess. The result is then compared against manual measurements (ground truth) to evaluate the error.

Project constraints:
* Camera: the stereo camera provided by the lab.
* Calibration: done by ourselves using a chessboard (10x7 squares, 9x6 inner corners, **25 mm per square**).
* Video: recorded by ourselves, holding one object whose real size can be measured.
* Libraries: OpenCV and NumPy only (plus Python standard modules).
* Input: video, not photos.

---

## Workflow & Interaction
The project is split into small scripts, one per task. All of them share the settings in `utils.py` and are run in this order:

1. **Capture Calibration Images** (`capture_calib.py`)
   * Hold the chessboard with both hands in front of the camera and stay still for a moment.
   * The program saves a pair automatically when the board is detected in the left AND right image, is still, and is in a different pose from the last saved pair.
   * Press **`SPACE`** to force a save (manual mode), **`Q`** to finish.
2. **Calibrate** (`calibrate.py`)
   * Calibrates the left camera, the right camera, then the stereo pair, and computes the rectification maps. Result is saved to `calib.npz`.
3. **Record Video** (`record_video.py`)
   * Stand upright in the center, full body in the frame, 1.5 - 2.5 m from the camera, with a plain background.
   * Hold the object in front of the chest, longest side facing the camera, not covered by the hand.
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

> Important: after calibration starts, do **not** change the focus, zoom, resolution, or lens position until the video is recorded. Any change invalidates the calibration.

---

## How to Run the Project

### Prerequisites
Make sure you have **Python 3.8+** installed. You will need:
* `opencv-python` (video capture, calibration, rectification, disparity)
* `numpy` (matrix and mathematical operations)

### Installation Steps
1. Download or clone the repository containing all scripts.
2. Open a terminal inside the project directory.
3. Install the dependencies:
   ```bash
   pip install opencv-python numpy
   ```
4. Make sure `utils.py` is in the same folder as the other scripts.
5. Measure one printed square with a ruler. If it is not 25 mm, edit `SQUARE_SIZE_MM` in `utils.py`.

### Running Step by Step
```bash
# 1. Capture chessboard pairs (aim for 25-30 pairs, varied position, distance, and tilt)
python capture_calib.py

# 2. Calibrate (target: all RMS < 0.5 px; 0.5-1.0 is usable; > 1.0 means redo step 1)
python calibrate.py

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
python capture_calib.py --source 1               # force camera index 1
python calibrate.py --alpha 1.0                  # keep the full field of view (black borders)
python calibrate.py --full-distortion            # free k3, for very wide lenses
python measure.py --video video_stereo.mp4 --scale 1.0   # full resolution, slower, more accurate
python measure.py --video video_stereo.mp4 --manual      # click points manually
python measure.py --video video_stereo.mp4 --person-roi 300,40,260,480 --object-roi 420,200,60,120 --no-show
```

### Ground Truth Format
`ground_truth.json` (all in cm; delete the lines you do not have):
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

## Project Structure
```
.
├── utils.py            # shared configuration and helper functions
├── camera.py           # automatic stereo camera opening (index, backend, MJPG)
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
  * **Person height:** the person is segmented as the pixels at the same depth as the body (a band of about +-45 cm). The floor plane is estimated with **RANSAC** and removed, and the largest connected component is kept. Height is the 3D distance from the top of the head to the floor plane. If the head or feet are cut off by the frame, that frame is flagged and not recorded.
  * **Object size:** `cv2.grabCut` on the first frame builds an HSV color histogram of the object. On each frame, color similarity is combined with a depth band (+-10 cm) around the previous object position. Length (longest side), width (shortest side), and height (vertical size) are computed from the object mask as 3D distances.
  * **Stabilization:** points are taken as the median of a small patch to resist noise. Per-frame results are summarized as median, mean, and standard deviation after outliers are removed with the **IQR rule**.

### 7. Error Propagation
* **The Theory:** Differentiating `Z = f * B / d` with respect to `d`:

  ```
  dZ = Z^2 / (f * B) * dd
  ```
  Depth error grows **quadratically** with distance. A half-pixel disparity error at 3 m is far more damaging than at 1.5 m. This is why the standing distance is limited to about 1.5 - 2.5 m, and the program warns above 300 cm.
* **Other error sources:**

  | Source | Explanation |
  |--------|-------------|
  | Calibration scale | `SQUARE_SIZE_MM` differs from the printed square, so every size is off in the same direction |
  | Calibration quality | High RMS, or too little pose variation |
  | Disparity noise | Plain textureless surfaces, poor lighting |
  | Segmentation | Mask edge off by 1-2 px, object covered by the hand, black hair with no disparity |
  | Working resolution | Measurement runs on a downscaled image for speed (use `--scale 1.0` for higher accuracy) |

### 8. Software Architecture
* **Automatic Camera Opening (`camera.py`):**
  * Camera indices differ between laptops (built-in webcam is usually 0, stereo camera is often 1 or 2). The module tries several indices and backends (DSHOW, MSMF, V4L2) and picks the one that actually outputs a side-by-side frame, requesting MJPG because raw formats are often limited to a very low fps at 3840x1080.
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

> This section will be filled after data collection with the stereo camera.

### Calibration Results

| Parameter | Value |
|-----------|-------|
| Pairs used | TBD |
| Left camera RMS (px) | TBD |
| Right camera RMS (px) | TBD |
| Stereo RMS (px) | TBD |
| Baseline (cm) | TBD |
| Focal length after rectification (px) | TBD |

### Rectification Proof

| | Median (px) | Trimmed mean (px) |
|---|-------------|-------------------|
| Before | TBD | TBD |
| After | TBD | TBD |

Insert `before_rectification.png` and `rectified_proof.png` here.

### Comparison with Real Size

| Measure | Estimate (cm) | Real (cm) | Error (cm) | Error (%) |
|---------|---------------|-----------|------------|-----------|
| Person height | TBD | TBD | TBD | TBD |
| Object length | TBD | TBD | TBD | TBD |
| Object width | TBD | TBD | TBD | TBD |
| Object height | TBD | TBD | TBD | TBD |

### Discussion
TBD.

---

## Limitations
* The object is visible from one side only, so length, width, and height are the dimensions seen from the camera. The thickness behind the object cannot be measured.
* Accuracy drops at long distances (depth error grows with the square of the distance).
* Completely plain surfaces are hard for the disparity algorithm to match.
* The video resolution must be the same as the resolution used during calibration.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Stereo camera not found | Close other apps using the camera (Zoom, OBS), then try `--source 0`, `1`, or `2` |
| Resolution is not 3840x1080 | Check the USB cable and port, and make sure the camera supports MJPG at that resolution |
| Calibration RMS above 1 px | Redo the capture: flatter board, sharper images, more pose variation |
| "Left/right swapped" warning | Handled automatically by `calibrate.py` (`swap` parameter) |
| All sizes off in the same direction | Re-measure the printed square and fix `SQUARE_SIZE_MM` in `utils.py` |
| Segmentation often fails | Use a plain background, enough light, or `--manual` |
| Noisy disparity | Wear textured clothes, add light, adjust the SGBM trackbars |
