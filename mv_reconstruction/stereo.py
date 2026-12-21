from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RectificationResult:
    left: np.ndarray
    right: np.ndarray
    valid_left: np.ndarray
    valid_right: np.ndarray
    homography_left: np.ndarray
    homography_right: np.ndarray
    rectified: bool
    vertical_error_mean: float
    vertical_error_median: float
    vertical_error_p90: float


def transform_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    transformed = cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
        np.asarray(homography, dtype=np.float64),
    )
    return transformed.reshape(-1, 2)


def rectify_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
    fundamental: np.ndarray,
) -> RectificationResult:
    height, width = image_a.shape[:2]
    size = (width, height)
    ok, transform_a, transform_b = cv2.stereoRectifyUncalibrated(
        points_a,
        points_b,
        fundamental,
        size,
    )

    if not ok:
        identity = np.eye(3, dtype=np.float64)
        full_mask = np.ones((height, width), dtype=bool)
        vertical_errors = np.abs(points_a[:, 1] - points_b[:, 1]) if len(points_a) else np.zeros(1)
        return RectificationResult(
            left=image_a,
            right=image_b,
            valid_left=full_mask,
            valid_right=full_mask.copy(),
            homography_left=identity,
            homography_right=identity.copy(),
            rectified=False,
            vertical_error_mean=float(np.mean(vertical_errors)),
            vertical_error_median=float(np.median(vertical_errors)),
            vertical_error_p90=float(np.percentile(vertical_errors, 90)),
        )

    rectified_a = cv2.warpPerspective(image_a, transform_a, size, flags=cv2.INTER_LINEAR, borderValue=0)
    rectified_b = cv2.warpPerspective(image_b, transform_b, size, flags=cv2.INTER_LINEAR, borderValue=0)

    ones = np.ones((height, width), dtype=np.uint8)
    valid_a = cv2.warpPerspective(ones, transform_a, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0
    valid_b = cv2.warpPerspective(ones, transform_b, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0

    rect_points_a = transform_points(points_a, transform_a)
    rect_points_b = transform_points(points_b, transform_b)
    vertical_errors = np.abs(rect_points_a[:, 1] - rect_points_b[:, 1]) if len(points_a) else np.zeros(1)

    return RectificationResult(
        left=rectified_a,
        right=rectified_b,
        valid_left=valid_a,
        valid_right=valid_b,
        homography_left=transform_a,
        homography_right=transform_b,
        rectified=True,
        vertical_error_mean=float(np.mean(vertical_errors)),
        vertical_error_median=float(np.median(vertical_errors)),
        vertical_error_p90=float(np.percentile(vertical_errors, 90)),
    )


def estimate_disparity_range(
    points_left: np.ndarray,
    points_right: np.ndarray,
    homography_left: np.ndarray,
    homography_right: np.ndarray,
    max_disparity: int,
    margin: int = 24,
) -> tuple[int, int]:
    """Estimate a robust disparity search window [d_min, d_max] from rectified inliers."""
    if len(points_left) < 8:
        return (-max_disparity, max_disparity)

    rect_left = transform_points(points_left, homography_left)
    rect_right = transform_points(points_right, homography_right)
    disparities = rect_left[:, 0] - rect_right[:, 0]
    disparities = disparities[np.isfinite(disparities)]
    if disparities.size < 8:
        return (-max_disparity, max_disparity)

    low_p, high_p = np.percentile(disparities, [5, 95])
    d_min = int(np.floor(low_p)) - margin
    d_max = int(np.ceil(high_p)) + margin

    # Clamp extreme search spans while preserving the observed central range.
    max_span = max(2 * max_disparity, 32)
    if d_max - d_min > max_span:
        center = 0.5 * (d_min + d_max)
        d_min = int(np.floor(center - max_span / 2))
        d_max = int(np.ceil(center + max_span / 2))

    if d_max <= d_min:
        return (-max_disparity, max_disparity)
    return (d_min, d_max)


def _shift_array(array: np.ndarray, disparity: int, fill_value: float = 0.0) -> np.ndarray:
    shifted = np.full_like(array, fill_value)
    if disparity > 0:
        if disparity < array.shape[1]:
            shifted[:, disparity:] = array[:, :-disparity]
    elif disparity < 0:
        if -disparity < array.shape[1]:
            shifted[:, :disparity] = array[:, -disparity:]
    else:
        shifted[:, :] = array
    return shifted


def shift_with_mask(
    image: np.ndarray,
    disparity: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = _shift_array(image.astype(np.float32), disparity, fill_value=0.0)
    base_mask = np.ones(image.shape[:2], dtype=np.float32) if valid_mask is None else valid_mask.astype(np.float32)
    mask = _shift_array(base_mask, disparity, fill_value=0.0)
    return shifted, mask


def _refine_subpixel(
    costs: np.ndarray,
    best_idx: np.ndarray,
    min_cost: np.ndarray,
    disparities: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    height, width = best_idx.shape
    num_disp = len(disparities)
    base_disp = disparities[best_idx].astype(np.float32)

    if num_disp < 3:
        return base_disp

    ys, xs = np.indices((height, width))
    interior = valid & (best_idx > 0) & (best_idx < num_disp - 1)
    idx_prev = np.clip(best_idx - 1, 0, num_disp - 1)
    idx_next = np.clip(best_idx + 1, 0, num_disp - 1)

    c_prev = costs[idx_prev, ys, xs]
    c_curr = min_cost
    c_next = costs[idx_next, ys, xs]

    finite = interior & np.isfinite(c_prev) & np.isfinite(c_curr) & np.isfinite(c_next)
    safe_prev = np.where(finite, c_prev, 0.0)
    safe_curr = np.where(finite, c_curr, 0.0)
    safe_next = np.where(finite, c_next, 0.0)

    denom = safe_prev - 2.0 * safe_curr + safe_next
    can_refine = finite & (denom > 1e-6)
    delta = np.where(can_refine, 0.5 * (safe_prev - safe_next) / np.where(can_refine, denom, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5).astype(np.float32)
    return base_disp + delta


def _apply_left_right_consistency(
    costs_left: np.ndarray,
    disparities: np.ndarray,
    disp_left: np.ndarray,
    valid_left: np.ndarray,
    lrc_threshold_px: float,
) -> np.ndarray:
    if lrc_threshold_px <= 0:
        return valid_left

    height, width = disp_left.shape
    costs_right = np.full_like(costs_left, np.inf)
    for idx, disparity in enumerate(disparities):
        costs_right[idx] = _shift_array(costs_left[idx], -int(disparity), fill_value=np.inf)

    best_idx_right = np.argmin(costs_right, axis=0)
    min_cost_right = np.take_along_axis(costs_right, best_idx_right[None, ...], axis=0)[0]
    valid_right = np.isfinite(min_cost_right)
    disp_right = disparities[best_idx_right].astype(np.float32)

    ys, xs = np.indices((height, width))
    rx = np.round(xs - disp_left).astype(np.int32)
    in_bounds = (rx >= 0) & (rx < width)

    consistent = np.zeros((height, width), dtype=bool)
    consistent[in_bounds] = valid_right[ys[in_bounds], rx[in_bounds]] & (
        np.abs(disp_left[in_bounds] - disp_right[ys[in_bounds], rx[in_bounds]]) <= lrc_threshold_px
    )
    return valid_left & consistent


def ssd_disparity(
    left: np.ndarray,
    right: np.ndarray,
    patch_size: int,
    max_disparity: int = 64,
    *,
    min_disparity: int | None = None,
    valid_left: np.ndarray | None = None,
    valid_right: np.ndarray | None = None,
    lrc_threshold_px: float = 0.0,
    subpixel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask-aware SSD block matcher with optional subpixel refinement and LRC filtering."""
    d_min = -max_disparity if min_disparity is None else int(min_disparity)
    d_max = int(max_disparity)
    disparities = np.arange(d_min, d_max + 1, dtype=np.int32)

    left_float = left.astype(np.float32) / 255.0
    right_float = right.astype(np.float32) / 255.0
    height, width = left_float.shape[:2]

    mask_l = np.ones((height, width), dtype=np.float32) if valid_left is None else valid_left.astype(np.float32)
    mask_r_bool = np.ones((height, width), dtype=bool) if valid_right is None else valid_right.astype(bool)
    area = float(patch_size * patch_size)
    kernel = (patch_size, patch_size)

    costs = np.full((len(disparities), height, width), np.inf, dtype=np.float32)
    for idx, disparity in enumerate(disparities):
        shifted, shifted_mask = shift_with_mask(right_float, int(disparity), mask_r_bool)
        valid = mask_l * shifted_mask
        sum_left2 = cv2.boxFilter((left_float**2) * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_right2 = cv2.boxFilter((shifted**2) * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_cross = cv2.boxFilter(left_float * shifted * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        count = cv2.boxFilter(valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)

        full_window = (mask_l > 0.5) & (count > 0.9 * area)
        cost = (sum_left2 + sum_right2 - 2.0 * sum_cross) / np.maximum(count, 1.0)
        costs[idx] = np.where(full_window, np.maximum(cost, 0.0), np.inf)

    best_idx = np.argmin(costs, axis=0)
    min_cost = np.take_along_axis(costs, best_idx[None, ...], axis=0)[0]
    valid_best = np.isfinite(min_cost)

    if subpixel:
        best_disp = _refine_subpixel(costs, best_idx, min_cost, disparities, valid_best)
    else:
        best_disp = disparities[best_idx].astype(np.float32)

    valid_best = _apply_left_right_consistency(costs, disparities, best_disp, valid_best, lrc_threshold_px)
    best_disp = np.where(valid_best, best_disp, 0.0).astype(np.float32)
    return best_disp, valid_best


def zncc_disparity(
    left: np.ndarray,
    right: np.ndarray,
    patch_size: int,
    min_disparity: int,
    max_disparity: int,
    *,
    valid_left: np.ndarray | None = None,
    valid_right: np.ndarray | None = None,
    lrc_threshold_px: float = 1.5,
    max_cost: float = 0.35,
    texture_threshold: float = 1e-4,
    subpixel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask-aware ZNCC stereo matcher with subpixel refinement and left-right consistency."""
    disparities = np.arange(int(min_disparity), int(max_disparity) + 1, dtype=np.int32)
    left_float = left.astype(np.float32) / 255.0
    right_float = right.astype(np.float32) / 255.0
    height, width = left_float.shape[:2]

    mask_l = np.ones((height, width), dtype=np.float32) if valid_left is None else valid_left.astype(np.float32)
    mask_r_bool = np.ones((height, width), dtype=bool) if valid_right is None else valid_right.astype(bool)
    area = float(patch_size * patch_size)
    kernel = (patch_size, patch_size)

    costs = np.full((len(disparities), height, width), np.inf, dtype=np.float32)
    for idx, disparity in enumerate(disparities):
        shifted, shifted_mask = shift_with_mask(right_float, int(disparity), mask_r_bool)
        valid = mask_l * shifted_mask

        count = cv2.boxFilter(valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_l = cv2.boxFilter(left_float * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_r = cv2.boxFilter(shifted * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_l2 = cv2.boxFilter((left_float * left_float) * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_r2 = cv2.boxFilter((shifted * shifted) * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_lr = cv2.boxFilter((left_float * shifted) * valid, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)

        inv_count = 1.0 / np.maximum(count, 1.0)
        mean_l = sum_l * inv_count
        mean_r = sum_r * inv_count
        var_l = np.maximum(sum_l2 * inv_count - mean_l * mean_l, 0.0)
        var_r = np.maximum(sum_r2 * inv_count - mean_r * mean_r, 0.0)
        cov = sum_lr * inv_count - mean_l * mean_r
        denom = np.sqrt(var_l * var_r)

        ok = (mask_l > 0.5) & (count > 0.9 * area) & (denom > texture_threshold)
        zncc = np.where(ok, cov / np.where(ok, denom, 1.0), -1.0)
        costs[idx] = np.where(ok, 1.0 - np.clip(zncc, -1.0, 1.0), np.inf)

    best_idx = np.argmin(costs, axis=0)
    min_cost = np.take_along_axis(costs, best_idx[None, ...], axis=0)[0]
    valid_best = np.isfinite(min_cost) & (min_cost <= max_cost)

    if subpixel:
        best_disp = _refine_subpixel(costs, best_idx, min_cost, disparities, valid_best)
    else:
        best_disp = disparities[best_idx].astype(np.float32)

    valid_best = _apply_left_right_consistency(costs, disparities, best_disp, valid_best, lrc_threshold_px)
    best_disp = np.where(valid_best, best_disp, 0.0).astype(np.float32)
    return best_disp, valid_best


def sgbm_disparity(
    left: np.ndarray,
    right: np.ndarray,
    block_size: int,
    min_disparity: int,
    max_disparity: int,
    *,
    valid_left: np.ndarray | None = None,
    valid_right: np.ndarray | None = None,
    lrc_threshold_px: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask-aware Semi-Global Block Matching (OpenCV StereoSGBM 3-way)."""
    bs = max(3, int(block_size))
    if bs % 2 == 0:
        bs += 1

    span = max(int(max_disparity) - int(min_disparity) + 1, 16)
    num_disparities = int(np.ceil(span / 16.0)) * 16
    disp12_max_diff = max(1, int(round(lrc_threshold_px))) if lrc_threshold_px > 0 else -1

    matcher = cv2.StereoSGBM_create(
        minDisparity=int(min_disparity),
        numDisparities=num_disparities,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        disp12MaxDiff=disp12_max_diff,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    left_u8 = left if left.dtype == np.uint8 else np.clip(left, 0, 255).astype(np.uint8)
    right_u8 = right if right.dtype == np.uint8 else np.clip(right, 0, 255).astype(np.uint8)
    raw = matcher.compute(left_u8, right_u8).astype(np.float32) / 16.0

    height, width = left_u8.shape[:2]
    valid = raw > (float(min_disparity) - 0.5)
    if valid_left is not None:
        valid &= valid_left.astype(bool)

    if valid_right is not None:
        ys, xs = np.indices((height, width))
        rx = np.round(xs - raw).astype(np.int32)
        in_r = (rx >= 0) & (rx < width)
        valid &= in_r
        valid[in_r] &= valid_right[ys[in_r], rx[in_r]]

    disparity = np.where(valid, raw, 0.0).astype(np.float32)
    return disparity, valid


def compute_disparity(
    method: str,
    left: np.ndarray,
    right: np.ndarray,
    patch_size: int,
    min_disparity: int,
    max_disparity: int,
    *,
    valid_left: np.ndarray | None = None,
    valid_right: np.ndarray | None = None,
    lrc_threshold_px: float = 1.5,
    zncc_max_cost: float = 0.35,
    subpixel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "zncc":
        return zncc_disparity(
            left,
            right,
            patch_size,
            min_disparity,
            max_disparity,
            valid_left=valid_left,
            valid_right=valid_right,
            lrc_threshold_px=lrc_threshold_px,
            max_cost=zncc_max_cost,
            subpixel=subpixel,
        )
    if method == "sgbm":
        return sgbm_disparity(
            left,
            right,
            patch_size,
            min_disparity,
            max_disparity,
            valid_left=valid_left,
            valid_right=valid_right,
            lrc_threshold_px=lrc_threshold_px,
        )
    if method == "ssd":
        return ssd_disparity(
            left,
            right,
            patch_size,
            max_disparity,
            min_disparity=min_disparity,
            valid_left=valid_left,
            valid_right=valid_right,
            lrc_threshold_px=lrc_threshold_px,
            subpixel=subpixel,
        )
    raise ValueError(f"Unsupported stereo method: {method!r}. Expected 'zncc', 'sgbm', or 'ssd'.")


def evaluate_disparity_against_sparse(
    disparity: np.ndarray,
    valid: np.ndarray,
    points_left: np.ndarray,
    points_right: np.ndarray,
    homography_left: np.ndarray,
    homography_right: np.ndarray,
) -> dict[str, float]:
    """Compare dense disparity against rectified sparse RANSAC correspondences."""
    height, width = disparity.shape[:2]
    rect_left = transform_points(points_left, homography_left)
    rect_right = transform_points(points_right, homography_right)
    sparse_disp = rect_left[:, 0] - rect_right[:, 0]

    in_bounds = (
        np.isfinite(rect_left[:, 0])
        & np.isfinite(rect_left[:, 1])
        & np.isfinite(sparse_disp)
        & (rect_left[:, 0] >= 0)
        & (rect_left[:, 0] <= width - 1)
        & (rect_left[:, 1] >= 0)
        & (rect_left[:, 1] <= height - 1)
    )
    if not np.any(in_bounds):
        return {
            "sparse_coverage": 0.0,
            "sparse_mae_px": 0.0,
            "sparse_median_ae_px": 0.0,
            "sparse_within_1px": 0.0,
            "sparse_within_2px": 0.0,
        }

    xs = np.round(rect_left[in_bounds, 0]).astype(np.int32)
    ys = np.round(rect_left[in_bounds, 1]).astype(np.int32)
    gt = sparse_disp[in_bounds]
    matched = valid[ys, xs]

    if not np.any(matched):
        return {
            "sparse_coverage": 0.0,
            "sparse_mae_px": 0.0,
            "sparse_median_ae_px": 0.0,
            "sparse_within_1px": 0.0,
            "sparse_within_2px": 0.0,
        }

    errors = np.abs(disparity[ys, xs][matched] - gt[matched])
    return {
        "sparse_coverage": float(np.mean(matched)),
        "sparse_mae_px": float(np.mean(errors)),
        "sparse_median_ae_px": float(np.median(errors)),
        "sparse_within_1px": float(np.mean(errors < 1.0)),
        "sparse_within_2px": float(np.mean(errors < 2.0)),
    }


def normalize_for_display(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    valid_mask = np.isfinite(values) if valid is None else (valid & np.isfinite(values))
    finite_values = values[valid_mask]

    if finite_values.size == 0:
        return np.zeros_like(values, dtype=np.float32)

    low, high = np.percentile(finite_values, [2, 98])
    if high <= low:
        high = low + 1.0

    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def close_small_holes_mask(
    valid: np.ndarray,
    valid_region: np.ndarray,
    radius: int = 10,
) -> np.ndarray:
    """Fill small interior occlusion holes in the validity mask without extrapolating into open regions."""
    size = 2 * max(int(radius), 1) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    return (valid | closed) & valid_region.astype(bool)


def fill_invalid_with_median(disparity: np.ndarray, valid: np.ndarray) -> np.ndarray:
    filled = disparity.astype(np.float32).copy()
    fill_value = float(np.median(filled[valid])) if np.any(valid) else 0.0
    filled[~valid] = fill_value
    return filled


def fill_invalid_disparity(disparity: np.ndarray, valid: np.ndarray, inpaint_radius: int = 5) -> np.ndarray:
    """Fill invalid disparity holes smoothly via Telea inpainting, preserving valid pixels."""
    filled = fill_invalid_with_median(disparity, valid)
    if not np.any(valid) or np.all(valid):
        return filled

    low = float(np.min(filled[valid]))
    high = float(np.max(filled[valid]))
    span = high - low
    if span <= 1e-6:
        return filled

    scaled = np.clip((filled - low) / span * 255.0, 0.0, 255.0).astype(np.uint8)
    holes = (~valid).astype(np.uint8) * 255
    inpainted = cv2.inpaint(scaled, holes, inpaint_radius, cv2.INPAINT_TELEA)
    restored = inpainted.astype(np.float32) / 255.0 * span + low
    return np.where(valid, disparity.astype(np.float32), restored).astype(np.float32)


def _grad_neumann(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grad_x = np.zeros_like(u)
    grad_y = np.zeros_like(u)
    grad_x[:, :-1] = u[:, 1:] - u[:, :-1]
    grad_y[:-1, :] = u[1:, :] - u[:-1, :]
    return grad_x, grad_y


def _div_neumann(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    div_x = np.zeros_like(px)
    div_y = np.zeros_like(py)

    div_x[:, 0] = px[:, 0]
    div_x[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    div_x[:, -1] = -px[:, -2]

    div_y[0, :] = py[0, :]
    div_y[1:-1, :] = py[1:-1, :] - py[:-2, :]
    div_y[-1, :] = -py[-2, :]
    return div_x + div_y


def denoise_rof(
    image: np.ndarray,
    initial: np.ndarray | None = None,
    tolerance: float = 0.02,
    tau: float = 0.125,
    tv_weight: float = 5.0,
    max_iter: int = 250,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Chambolle dual ROF total-variation denoising with Neumann boundary conditions."""
    img = image.astype(np.float32)
    if valid is not None and not np.all(valid):
        img = fill_invalid_disparity(img, valid)

    u = img.copy() if initial is None else initial.astype(np.float32).copy()
    if valid is not None and initial is not None and not np.all(valid):
        u = fill_invalid_disparity(u, valid)

    px = np.zeros_like(u)
    py = np.zeros_like(u)
    error = np.inf
    iteration = 0

    while error > tolerance and iteration < max_iter:
        old_u = u.copy()
        grad_x, grad_y = _grad_neumann(u)

        px_new = px + (tau / tv_weight) * grad_x
        py_new = py + (tau / tv_weight) * grad_y

        norm_new = np.maximum(1.0, np.sqrt(px_new * px_new + py_new * py_new))
        px = px_new / norm_new
        py = py_new / norm_new

        u = img + tv_weight * _div_neumann(px, py)
        error = float(np.linalg.norm(u - old_u) / np.sqrt(u.size))
        iteration += 1

    texture = img - u
    if valid is not None and np.any(valid):
        misfit_rms = float(np.linalg.norm(texture[valid]) / np.sqrt(valid.sum()))
    else:
        misfit_rms = float(np.linalg.norm(texture) / np.sqrt(u.size))
    return u, texture, iteration, misfit_rms
