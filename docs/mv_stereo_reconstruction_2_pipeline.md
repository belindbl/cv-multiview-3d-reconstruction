# Pipeline notes for `mv_reconstruction`

This pipeline reconstructs 3D scene structure from three views of the same rigid scene. It started in [`mv_stereo_reconstruction.ipynb`](../mv_stereo_reconstruction.ipynb) and is implemented as a modular Python package under [`mv_reconstruction/`](../mv_reconstruction/) with [`main.py`](../main.py) as the CLI entrypoint.

It produces:

- a sparse relative 3D point cloud (`sparse_reconstruction.png`, `sparse_reconstruction.ply`, and optional interactive PyVista 3D view via `--view-3d`),
- camera matrices for all three views (`P1`, `P2`, `P3`),
- mask-aware ZNCC, SGBM, and SSD stereo disparity maps with sparse-landmark accuracy metrics,
- Neumann-boundary ROF total-variation denoised disparity maps,
- structured run diagnostics in `summary.json`.

The 3D reconstruction is relative rather than metric because the input images do not include measured camera intrinsics; the pipeline uses an approximate calibration matrix `K` with focal length `1.2 * max(width, height)` centered on the image.

## Input data

The default run uses the three `University Library` views from the [Oxford VGG Multi-view Data](https://www.robots.ox.ac.uk/~vgg/data/mview/) dataset:

- `figures/001.jpg` (Image 0, center view)
- `figures/002.jpg` (Image 1, right view)
- `figures/003.jpg` (Image 2, left view)

## Pipeline

```mermaid
flowchart TD
    A[Load three views] --> B[Extract SIFT features]
    B --> C[Match descriptors with ratio test]
    C --> D["Estimate F (RANSAC) and E (essential matrix)"]
    D --> E["Recover P1, P2 and triangulate pair (0, 1)"]
    E --> F[Resect third camera P3 with RANSAC DLT]
    F --> G["Triangulate extra (0, 2) points and export PLY"]
    D --> H[Mask-aware uncalibrated rectification]
    H --> I[Estimate guided disparity range from inliers]
    I --> J["Compute ZNCC/SSD disparity (subpixel + LRC)"]
    J --> K[Apply Neumann-boundary ROF smoothing]
    I --> L[Compute SGBM 3-way comparison]
```

## Stages

### 1. Feature extraction and matching

OpenCV RANSAC is seeded deterministically (`cv2.setRNGSeed`) at startup. Up to `8000` SIFT features are extracted per view (`--max-features`) and matched with Lowe's ratio test (`0.75`, with optional mutual cross-checking via `--mutual-matching`).

Observed counts on the sample views:

- SIFT keypoints: `8,001` (Image 0), `8,000` (Image 1), `7,562` (Image 2),
- raw matches: `1,084` (`0-1`), `1,498` (`0-2`).

### 2. Epipolar geometry and relative pose

OpenCV `FM_RANSAC` filters correspondences for image pairs `0-1` and `0-2`. A direct normalized eight-point implementation (`compute_fundamental_normalized`) is also computed on the `0-1` inliers and logged in `summary.json` alongside `fundamental_cv`.

For relative pose recovery between Image 0 and Image 1, `recover_relative_pose` estimates the essential matrix directly with `cv2.findEssentialMat(..., method=cv2.RANSAC)` and decomposes it with `cv2.recoverPose` using the approximate calibration `K`.

Observed checks for image pair `0-1`:

- `591` fundamental-matrix RANSAC inliers,
- `574` pose inliers surviving positive depth and `< 2 px` reprojection error in both views.

### 3. Two-view triangulation and third-view resection

The first two normalized cameras are set to `P1 = [I | 0]` and `P2 = [R | t]`. Matched `0-1` inliers are triangulated via linear DLT and filtered for finite coordinates, positive depth in both cameras, and `< 2 px` reprojection error.

Image 2 is matched back to Image 0 (`965` RANSAC inliers). Shared Image 0 keypoints link the triangulated 3D points to 2D observations in Image 2, and `P3` is estimated via RANSAC camera resection (`ransac_camera_resection`).

Observed third-view resection metrics:

- `184` shared 2D-to-3D correspondences (`184` resection inliers),
- `0.52 px` mean / `0.45 px` median / `0.95 px` p90 reprojection error.

### 4. Multi-view point cloud expansion and 3D export

After `P3` is oriented consistently, remaining `0-2` RANSAC inliers not already triangulated in pair `0-1` are triangulated using `K @ P1` and `P3` (filtered by positive depth and `< 2 px` reprojection error in both views). RGB colors are sampled from Image 0.

Observed sparse reconstruction result:

- `1,354` total triangulated 3D points (`574` from pair `0-1` plus `780` from pair `0-2`),
- exported as an upright RGB point cloud to `outputs/sparse_reconstruction.ply` and rendered to `outputs/sparse_reconstruction.png` (or interactively in PyVista with `--view-3d`).

### 5. Mask-aware rectification and guided disparity range

Images 0 and 1 are rectified with `cv2.stereoRectifyUncalibrated`, and binary validity masks (`valid_left`, `valid_right`) are warped with the same homographies (`INTER_NEAREST`) so black warped border regions are excluded from stereo matching.

Transformed RANSAC inliers provide both rectification diagnostics and a robust disparity search window (`5th` to `95th` percentile plus margin) so block matching avoids false matches on repetitive architectural patterns.

Observed rectification metrics:

- vertical epipolar error: `0.33 px` median (`0.36 px` mean, `0.73 px` p90),
- valid warped coverage: `76.5%` (left), `92.0%` (right),
- guided disparity range: `[-32, 32]` px.

### 6. Dense stereo disparity and ROF smoothing

The default stereo matcher is mask-aware **ZNCC** (`--stereo-method zncc`, with `sgbm` and `ssd` also available) evaluated across `7x7`, `11x11`, and `19x19` patches. ZNCC normalizes local mean and variance for brightness/contrast invariance, rejects low-texture patches, applies parabolic subpixel refinement, and filters occlusions via a left-right consistency (LRC) check derived from the left cost volume.

**ROF total-variation denoising** (`denoise_rof`) uses Chambolle's dual algorithm with Neumann (zero-flux) boundary conditions to avoid border wrap-around artifacts. Small interior occlusion holes are initialized via Telea inpainting and bounded by morphological closing (`close_small_holes_mask`) so empty sky and warped borders remain masked. A **StereoSGBM (3-way)** map (`7x7` block size) is also computed for comparison (`stereo_comparison.png`).

Observed dense disparity accuracy against rectified sparse RANSAC inliers:

| Method | Valid coverage (in rectified left) | Sparse coverage | Median abs. error | Within 1 px | Within 2 px |
|---|---:|---:|---:|---:|---:|
| ZNCC `7x7` | 52.0% | 88.8% | 0.25 px | 90.3% | 96.8% |
| ZNCC `11x11` | 56.9% | 93.6% | 0.29 px | 90.6% | 97.5% |
| ZNCC `19x19` | 59.5% | 94.4% | 0.40 px | 82.8% | 93.5% |
| ZNCC `11x11` + ROF (`tv_weight=5`) | 78.5% | 98.5% | 0.31 px | 89.0% | 97.1% |
| SGBM 3-way (`7x7`) | 72.0% | 97.6% | 0.26 px | 93.2% | 97.6% |

## Outputs

Running `uv run python main.py --output-dir outputs` writes:

- `input_views.png`, `raw_matches_01.png`, `raw_matches_02.png`, `inlier_matches_01.png`, `inlier_matches_02.png`
- `image2_resection.png`, `sparse_reconstruction.png`, `sparse_reconstruction.ply`
- `rectified_pair.png`, `disparities.png`, `rof_disparities.png`, `rof_weight_sweep.png`, `stereo_comparison.png`
- `summary.json`

## Limitations

- The 3D reconstruction has arbitrary scale because camera calibration `K` is approximate rather than measured.
- Uncalibrated rectification still introduces projective skew and crops portions of the input views (`~23.5%` border area in the rectified left frame).
- Textureless regions (such as clear sky and uniform grass) have no reliable stereo correspondences and remain masked out.
- Multi-view geometry does not yet run joint nonlinear bundle adjustment across all three cameras and points.
