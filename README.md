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

This section reports **Experiment 1**, the first full run of the pipeline. Items marked TBD are filled in after the manual measurement and the quantitative rectification check.

### Experiment 1 Summary

| Item | Value |
|------|-------|
| Input | Stereo video, side-by-side (left | right), indoor lab |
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
| Translation T (mm) | (-108.319, -1.085, 9.349) |
| Focal length left (original) | fx 1569.5 px, fy 1563.2 px |
| Focal length right (original) | fx 1585.6 px, fy 1576.7 px |
| Principal point left | (1030.0, 539.3) |
| Principal point right | (1075.2, 556.0) |
| Focal length after rectification | 2003.0 px |
| Row difference of corners after rectification | mean 0.508 px, max 2.400 px |
| Left/right swap | no |
| Pairs captured / used | 31 captured, all detected in both images; 26 used (5 pairs with per-image error above 1.0 px were discarded automatically: pair_0001, 0013, 0024, 0028, 0030) |

Rotation of the right camera relative to the left (from R): about **7.0 degrees** around the vertical axis (cameras toed in) and about **3.3 degrees** around the horizontal axis, with almost no roll. Rating from `calibrate.py`: **sufficient** (worst RMS 0.531 px, in the 0.5 - 1.0 px range). The two single-camera RMS values (0.33 px) are good, while the stereo RMS is slightly above the 0.5 px target.

Two points worth noting:

* **Rectification zooms the image.** The focal length grows from 1569.5 px to 2003.0 px (about 28 percent), close to the 30 percent warning limit. With `--alpha 0` the borders are cropped, so the usable field of view shrinks. This is one reason the feet of the person fall outside the rectified frame.
* **The baseline is short (10.87 cm).** A short baseline gives small disparity at long range, so depth is less accurate (see the sensitivity table below).

Depth change caused by an error of 1 px in disparity, using f = 2003 px and B = 108.73 mm:

| Distance Z | Depth error per 1 px disparity |
|------------|--------------------------------|
| 1.5 m | about 1.0 cm |
| 2.0 m | about 1.8 cm |
| 2.5 m | about 2.9 cm |
| 3.4 m | about 5.4 cm |

### Rectification Proof

The rectified pair (`rectified_proof.png`) with green horizontal lines every 40 px shows that the same physical points lie on the same rows in both images. Visible examples: the glasses and eyes of the person, the shoulder badge, the laptop and chair on the left, and the edge of the cabinet on the right all sit on the same green lines in the left and right image. Qualitatively, rectification is **good**.

Quantitative check on the calibration chessboard corners: mean row difference **0.508 px**, maximum **2.400 px**.

| | Median of row difference (px) | Trimmed mean (px) |
|---|---|---|
| Before rectification (`rectify_demo.py`) | 74.65 | 72.18 |
| After rectification (`rectify_demo.py`) | 0.60 | 0.66 |

ORB feature matching between the left and right image (996 matches before, 1131 after) shows the median row difference dropping from **74.65 px to 0.60 px**, below the 1 px target. `rectify_demo.py` rates the rectification as good.

### Measurement Output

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

### Comparison with Real Size

| Measure | Estimate (cm) | Real (cm) | Error (cm) | Error (%) |
|---------|---------------|-----------|------------|-----------|
| Person height | 117.6 | 169.0 | -51.4 | -30.4 |
| Object length | not valid | N/A | N/A | N/A |
| Object width | not valid | N/A | N/A | N/A |
| Object height | not valid | N/A | N/A | N/A |
| Distance to person | 314.1 (median) | not fixed | N/A | N/A |

The person height was measured manually as 169 cm. The video of Experiment 1 contains **no held object**, so the object rows have no ground truth and the object values in the CSV are not meaningful (the tracker locked onto a background region). In this clip the person **walked toward the camera**, so there is no single real distance to compare with (the program reports about 343 cm at the start and about 172 cm near the end). Distance accuracy is evaluated on the separate recordings where the person stands still at 2.0 m and 2.5 m.

### Discussion

Calibration and rectification are good, so the geometry is not the main source of error. The unreliable values come from how the video was recorded and how the objects were segmented:

| Problem | Evidence | Effect |
|---------|----------|--------|
| No object in the video | Object distance about 700 cm while the person is at 170 - 340 cm. The object box sits on a seated person in the background | Object dimensions are meaningless |
| Distance too far | Person starts at 343 cm. At this range 1 px of disparity error is about 5.4 cm of depth | Large depth error |
| Incomplete person mask | Height 117 cm, large holes in the disparity on the dark jacket and trousers | Height underestimated |
| Rectification zoom and person partly outside the frame | Focal grows by 28 percent, 13 flagged frames | Few valid height frames |
| Walking clip, person turned sideways | Person walks toward the camera (343 to 172 cm) and is sideways at the start | Height varies with pose and distance, few valid frames |
| Untuned disparity | Holes and speckle in the disparity map | Unstable values |

Other likely contributors to the underestimated height: a wrong floor plane from RANSAC, and dark curly hair giving weak disparity at the top of the head.

### Plan for Experiment 2

1. **Distance:** stand still at 2.0 m and 2.5 m (as in the reference recordings), mark the spots on the floor, and measure the distances with a tape. Evaluate these still recordings with `measure.py` and `evaluate.py` against the 169 cm height and the tape distances.
2. **Full body in frame:** lower or tilt the camera, or move it back, so head and feet are inside the rectified image. Consider recalibrating with `--alpha 1.0` to keep more of the field of view.
3. **Record with the object:** Experiment 1 had no held object. Hold it in front of the chest, longest side facing the camera, not covered by the hand, textured, not shiny. Select the object ROI **on the object** at the first frame.
4. **Stand still:** upright, facing the camera, for at least 5 seconds.
5. **Textured clothing and plain background:** avoid fully black clothes, keep at least 1 m clear behind the subject.
6. **Tune disparity:** use the "Tuning SGBM" trackbars until the person and object are filled in, then run `measure.py --scale 1.0` for the final result.
7. **Ground truth:** measure body height (state with or without shoes), object length, width, height, and distances right after recording, and fill in `ground_truth.json` before running `evaluate.py`.
8. **Optional:** add 10 to 15 more calibration pairs to bring the stereo RMS below 0.5 px.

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
