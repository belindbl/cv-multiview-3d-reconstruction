from __future__ import annotations

import cv2
import numpy as np


def rectify_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
    fundamental: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    size = (image_a.shape[1], image_a.shape[0])
    ok, transform_a, transform_b = cv2.stereoRectifyUncalibrated(
        points_a,
        points_b,
        fundamental,
        size,
    )

    if not ok:
        return image_a, image_b, False

    rectified_a = cv2.warpPerspective(image_a, transform_a, size)
    rectified_b = cv2.warpPerspective(image_b, transform_b, size)
    return rectified_a, rectified_b, True


def shift_with_mask(image: np.ndarray, disparity: int) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.zeros_like(image, dtype=np.float32)
    mask = np.zeros_like(image, dtype=np.float32)

    if disparity > 0:
        shifted[:, disparity:] = image[:, :-disparity]
        mask[:, disparity:] = 1
    elif disparity < 0:
        shifted[:, :disparity] = image[:, -disparity:]
        mask[:, :disparity] = 1
    else:
        shifted[:, :] = image
        mask[:, :] = 1

    return shifted, mask


def ssd_disparity(
    left: np.ndarray,
    right: np.ndarray,
    patch_size: int,
    max_disparity: int,
) -> tuple[np.ndarray, np.ndarray]:
    left_float = left.astype(np.float32) / 255.0
    right_float = right.astype(np.float32) / 255.0
    best_cost = np.full(left_float.shape, np.inf, dtype=np.float32)
    best_disp = np.zeros(left_float.shape, dtype=np.float32)
    valid_best = np.zeros(left_float.shape, dtype=bool)
    area = patch_size * patch_size

    for disparity in range(-max_disparity, max_disparity + 1):
        shifted, valid = shift_with_mask(right_float, disparity)
        kernel = (patch_size, patch_size)
        sum_left2 = cv2.boxFilter(
            (left_float**2) * valid,
            -1,
            kernel,
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        sum_right2 = cv2.boxFilter(
            (shifted**2) * valid,
            -1,
            kernel,
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        sum_cross = cv2.boxFilter(
            left_float * shifted * valid,
            -1,
            kernel,
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        count = cv2.boxFilter(
            valid,
            -1,
            kernel,
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        cost = (sum_left2 + sum_right2 - 2 * sum_cross) / np.maximum(count, 1)
        full_window = count > 0.9 * area
        update = full_window & (cost < best_cost)
        best_cost[update] = cost[update]
        best_disp[update] = float(disparity)
        valid_best |= update

    best_disp[~valid_best] = 0
    return best_disp, valid_best


def normalize_for_display(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    valid = np.isfinite(values) if valid is None else valid
    finite_values = values[valid]

    if finite_values.size == 0:
        return np.zeros_like(values, dtype=np.float32)

    low, high = np.percentile(finite_values, [2, 98])
    if high <= low:
        high = low + 1

    return np.clip((values - low) / (high - low), 0, 1).astype(np.float32)


def denoise_rof(
    image: np.ndarray,
    initial: np.ndarray | None = None,
    tolerance: float = 0.02,
    tau: float = 0.125,
    tv_weight: float = 18.0,
    max_iter: int = 250,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    image = image.astype(np.float32)
    u = image.copy() if initial is None else initial.astype(np.float32).copy()
    px = np.zeros_like(image)
    py = np.zeros_like(image)
    error = np.inf
    iteration = 0

    while error > tolerance and iteration < max_iter:
        old_u = u.copy()
        grad_x = np.roll(u, -1, axis=1) - u
        grad_y = np.roll(u, -1, axis=0) - u

        px_new = px + (tau / tv_weight) * grad_x
        py_new = py + (tau / tv_weight) * grad_y

        norm_new = np.maximum(1, np.sqrt(px_new**2 + py_new**2))
        px = px_new / norm_new
        py = py_new / norm_new

        div_p = (px - np.roll(px, 1, axis=1)) + (py - np.roll(py, 1, axis=0))
        u = image + tv_weight * div_p

        error = np.linalg.norm(u - old_u) / np.sqrt(image.size)
        iteration += 1

    texture = image - u
    misfit_rms = np.linalg.norm(texture) / np.sqrt(image.size)
    return u, texture, iteration, misfit_rms


def fill_invalid_with_median(disparity: np.ndarray, valid: np.ndarray) -> np.ndarray:
    filled = disparity.astype(np.float32).copy()
    fill_value = float(np.median(filled[valid])) if np.any(valid) else 0.0
    filled[~valid] = fill_value
    return filled

