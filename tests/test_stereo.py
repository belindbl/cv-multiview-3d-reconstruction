from __future__ import annotations

import cv2
import numpy as np
import pytest

from mv_reconstruction.stereo import (
    compute_disparity,
    denoise_rof,
    estimate_disparity_range,
    evaluate_disparity_against_sparse,
    sgbm_disparity,
    ssd_disparity,
    zncc_disparity,
)


def _make_textured_stereo_pair(
    height: int = 80,
    width: int = 120,
    shift_px: float = 6.0,
    gain: float = 1.0,
    bias: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic stereo pair where right[y, x - shift_px] == left[y, x]."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(30.0, 210.0, size=(height, width)).astype(np.float32)
    left = cv2.GaussianBlur(base, (5, 5), 1.1)

    # Warp left by -shift_px along x so feature at x in left appears at x - shift_px in right.
    transform = np.array([[1.0, 0.0, -shift_px], [0.0, 1.0, 0.0]], dtype=np.float32)
    right = cv2.warpAffine(left, transform, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    right = np.clip(right * gain + bias, 0.0, 255.0)
    return left.astype(np.uint8), right.astype(np.uint8)


def test_zncc_recovers_subpixel_disparity_under_brightness_shift() -> None:
    left, right = _make_textured_stereo_pair(shift_px=5.4, gain=1.25, bias=18.0)

    disp, valid = zncc_disparity(
        left,
        right,
        patch_size=9,
        min_disparity=-2,
        max_disparity=12,
        lrc_threshold_px=1.5,
        subpixel=True,
    )

    interior = valid[15:-15, 25:-25]
    assert interior.mean() > 0.90
    error = np.abs(disp[15:-15, 25:-25][interior] - 5.4)
    assert float(np.median(error)) < 0.25


def test_zncc_respects_warped_validity_masks() -> None:
    left, right = _make_textured_stereo_pair(shift_px=4.0)
    valid_left = np.ones(left.shape, dtype=bool)
    valid_left[:, :20] = False
    left[:, :20] = 0
    right[:, :20] = 0

    disp, valid = zncc_disparity(
        left,
        right,
        patch_size=7,
        min_disparity=0,
        max_disparity=10,
        valid_left=valid_left,
        valid_right=valid_left,
    )

    assert not np.any(valid[:, :20])
    assert np.all(disp[:, :20] == 0.0)


def test_lrc_rejects_occluded_stripe() -> None:
    left, right = _make_textured_stereo_pair(shift_px=6.0)
    # Corrupt a strip in the right image to simulate occlusion / missing correspondence.
    right[:, 45:60] = 0

    _, valid_no_lrc = zncc_disparity(left, right, patch_size=7, min_disparity=0, max_disparity=12, lrc_threshold_px=0.0, max_cost=0.9)
    _, valid_lrc = zncc_disparity(left, right, patch_size=7, min_disparity=0, max_disparity=12, lrc_threshold_px=1.0, max_cost=0.9)

    assert valid_lrc.sum() < valid_no_lrc.sum()


def test_sgbm_and_ssd_recover_known_disparity() -> None:
    left, right = _make_textured_stereo_pair(shift_px=7.0)

    disp_sgbm, valid_sgbm = sgbm_disparity(left, right, block_size=5, min_disparity=0, max_disparity=16)
    interior_sgbm = valid_sgbm[15:-15, 25:-25]
    assert interior_sgbm.mean() > 0.80
    assert float(np.median(np.abs(disp_sgbm[15:-15, 25:-25][interior_sgbm] - 7.0))) < 0.5

    disp_ssd, valid_ssd = ssd_disparity(left, right, patch_size=9, min_disparity=0, max_disparity=12, lrc_threshold_px=1.5)
    interior_ssd = valid_ssd[15:-15, 25:-25]
    assert interior_ssd.mean() > 0.85
    assert float(np.median(np.abs(disp_ssd[15:-15, 25:-25][interior_ssd] - 7.0))) < 0.25


def test_compute_disparity_rejects_unknown_method() -> None:
    img = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported stereo method"):
        compute_disparity("invalid", img, img, 5, -4, 4)


def test_estimate_disparity_range_ignores_extreme_outliers() -> None:
    rng = np.random.default_rng(0)
    n = 100
    pts_left = np.column_stack([rng.uniform(100, 400, n), rng.uniform(50, 300, n)]).astype(np.float32)
    true_disp = rng.uniform(-10.0, 12.0, n).astype(np.float32)
    true_disp[:2] = -250.0
    true_disp[-2:] = 250.0
    pts_right = np.column_stack([pts_left[:, 0] - true_disp, pts_left[:, 1]]).astype(np.float32)

    identity = np.eye(3, dtype=np.float64)
    d_min, d_max = estimate_disparity_range(pts_left, pts_right, identity, identity, max_disparity=64, margin=16)

    assert -35 <= d_min <= -20
    assert 20 <= d_max <= 35


def test_evaluate_disparity_against_sparse() -> None:
    disp = np.full((60, 80), 4.5, dtype=np.float32)
    valid = np.ones((60, 80), dtype=bool)
    pts_left = np.array([[20.0, 20.0], [40.0, 30.0], [60.0, 40.0]], dtype=np.float32)
    pts_right = np.array([[15.5, 20.0], [35.0, 30.0], [56.0, 40.0]], dtype=np.float32)
    identity = np.eye(3, dtype=np.float64)

    metrics = evaluate_disparity_against_sparse(disp, valid, pts_left, pts_right, identity, identity)
    assert metrics["sparse_coverage"] == pytest.approx(1.0)
    assert metrics["sparse_median_ae_px"] == pytest.approx(0.5)
    assert metrics["sparse_within_1px"] == pytest.approx(1.0)


def test_denoise_rof_neumann_no_wraparound_and_reduces_noise() -> None:
    # Linear ramp tests symmetric Neumann boundary behavior (no periodic wrap-around cliff).
    ramp = np.tile(np.linspace(0.0, 10.0, 64, dtype=np.float32), (64, 1))
    smoothed_ramp, _, _, _ = denoise_rof(ramp, tv_weight=2.0, tolerance=1e-3)
    left_delta = float(smoothed_ramp[32, 0] - ramp[32, 0])
    right_delta = float(smoothed_ramp[32, -1] - ramp[32, -1])
    assert left_delta == pytest.approx(-right_delta, abs=1e-3)

    # Piecewise constant disparity with additive noise should have lower error after ROF.
    rng = np.random.default_rng(1)
    clean = np.zeros((64, 64), dtype=np.float32)
    clean[:, 32:] = 10.0
    noisy = clean + rng.normal(0.0, 1.5, size=clean.shape).astype(np.float32)

    denoised, _, iterations, _ = denoise_rof(noisy, tv_weight=3.0, tolerance=1e-3)
    assert iterations > 0
    assert np.linalg.norm(denoised - clean) < 0.5 * np.linalg.norm(noisy - clean)
