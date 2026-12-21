from __future__ import annotations

import cv2
import numpy as np


def homogeneous(points: np.ndarray) -> np.ndarray:
    return np.vstack([points.T, np.ones(points.shape[0])])


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix)
    if norm == 0:
        return matrix
    if abs(matrix[-1, -1]) > 1e-6 * norm:
        return matrix / matrix[-1, -1]
    return matrix / norm


def normalize_points_2d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = points / points[2]
    mean = points[:2].mean(axis=1)
    centered = points[:2] - mean[:, None]
    mean_dist = np.mean(np.sqrt(np.sum(centered**2, axis=0)))
    scale = np.sqrt(2) / mean_dist if mean_dist > 1e-12 else 1.0
    transform = np.array(
        [
            [scale, 0, -scale * mean[0]],
            [0, scale, -scale * mean[1]],
            [0, 0, 1],
        ],
        dtype=float,
    )
    return transform @ points, transform


def normalize_points_3d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = points / points[3]
    mean = points[:3].mean(axis=1)
    centered = points[:3] - mean[:, None]
    mean_dist = np.mean(np.sqrt(np.sum(centered**2, axis=0)))
    scale = np.sqrt(3) / mean_dist if mean_dist > 1e-12 else 1.0
    transform = np.array(
        [
            [scale, 0, 0, -scale * mean[0]],
            [0, scale, 0, -scale * mean[1]],
            [0, 0, scale, -scale * mean[2]],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    return transform @ points, transform


def compute_fundamental(points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    count = points1.shape[1]
    if points2.shape[1] != count:
        raise ValueError("Number of points does not match.")
    if count < 8:
        raise ValueError("At least 8 correspondences are required.")

    design = np.zeros((count, 9))
    for i in range(count):
        design[i] = [
            points2[0, i] * points1[0, i],
            points2[0, i] * points1[1, i],
            points2[0, i] * points1[2, i],
            points2[1, i] * points1[0, i],
            points2[1, i] * points1[1, i],
            points2[1, i] * points1[2, i],
            points2[2, i] * points1[0, i],
            points2[2, i] * points1[1, i],
            points2[2, i] * points1[2, i],
        ]

    _, _, vh = np.linalg.svd(design)
    fundamental = vh[-1].reshape(3, 3)
    u, singular_values, vh = np.linalg.svd(fundamental)
    singular_values[2] = 0
    fundamental = u @ np.diag(singular_values) @ vh
    return normalize_matrix(fundamental)


def compute_fundamental_normalized(points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    points1_norm, transform1 = normalize_points_2d(points1)
    points2_norm, transform2 = normalize_points_2d(points2)
    fundamental_norm = compute_fundamental(points1_norm, points2_norm)
    fundamental = transform2.T @ fundamental_norm @ transform1
    return normalize_matrix(fundamental)


def compute_epipole(fundamental: np.ndarray) -> np.ndarray:
    _, _, vh = np.linalg.svd(fundamental)
    epipole = vh[-1]
    return epipole / epipole[2]


def simple_calibration(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    focal_length = 1.2 * max(width, height)
    return np.array(
        [[focal_length, 0, width / 2], [0, focal_length, height / 2], [0, 0, 1]],
        dtype=float,
    )


def normalize_image_points(points: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    normalized = np.linalg.inv(calibration) @ homogeneous(points)
    return (normalized[:2] / normalized[2]).T


def triangulate_points(
    points1: np.ndarray,
    points2: np.ndarray,
    camera1: np.ndarray,
    camera2: np.ndarray,
) -> np.ndarray:
    points_3d = np.zeros((points1.shape[0], 4), dtype=float)

    for i, (point1, point2) in enumerate(zip(points1, points2)):
        design = np.vstack(
            [
                point1[0] * camera1[2] - camera1[0],
                point1[1] * camera1[2] - camera1[1],
                point2[0] * camera2[2] - camera2[0],
                point2[1] * camera2[2] - camera2[1],
            ]
        )
        _, _, vh = np.linalg.svd(design)
        point_h = vh[-1]
        points_3d[i] = point_h / point_h[-1]

    return points_3d


def recover_relative_pose(
    fundamental: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    calibration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    essential, essential_mask = cv2.findEssentialMat(
        points1,
        points2,
        calibration,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )
    if essential is None or essential.shape != (3, 3):
        essential = calibration.T @ fundamental @ calibration
        essential_mask = None

    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        points1,
        points2,
        calibration,
        mask=essential_mask,
    )
    return rotation, translation, pose_mask.ravel() > 0


def compute_camera_resection(points_2d: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    if points_2d.shape[1] < 6:
        raise ValueError("At least 6 correspondences are required for camera resection.")

    points_2d_norm, transform_2d = normalize_points_2d(points_2d)
    points_3d_norm, transform_3d = normalize_points_3d(points_3d)
    count = points_2d.shape[1]
    design = np.zeros((2 * count, 12))

    for i in range(count):
        point_3d = points_3d_norm[:, i]
        u, v, w = points_2d_norm[:, i]
        design[2 * i, 4:8] = -w * point_3d
        design[2 * i, 8:12] = v * point_3d
        design[2 * i + 1, 0:4] = w * point_3d
        design[2 * i + 1, 8:12] = -u * point_3d

    _, _, vh = np.linalg.svd(design)
    camera_norm = vh[-1].reshape(3, 4)
    camera = np.linalg.inv(transform_2d) @ camera_norm @ transform_3d
    return camera / np.linalg.norm(camera)


def project(camera: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    projected = camera @ points_3d
    return (projected[:2] / projected[2]).T


def camera_center(camera: np.ndarray) -> np.ndarray:
    _, _, vh = np.linalg.svd(camera)
    center = vh[-1]
    return (center / center[-1])[:3]


def reprojection_errors(
    camera: np.ndarray,
    points_3d: np.ndarray,
    observed_points: np.ndarray,
) -> np.ndarray:
    return np.linalg.norm(project(camera, points_3d) - observed_points, axis=1)


def ransac_camera_resection(
    points_2d: np.ndarray,
    points_3d: np.ndarray,
    sample_size: int,
    threshold_px: float,
    max_iter: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(points_2d) < 6:
        raise ValueError("At least 6 correspondences are required for camera resection.")

    rng = np.random.default_rng(random_seed)
    sample_size = min(sample_size, len(points_2d))
    best_inliers = np.zeros(len(points_2d), dtype=bool)
    points_2d_h = homogeneous(points_2d)
    points_3d_h = points_3d.T

    for _ in range(max_iter):
        sample = rng.choice(len(points_2d), sample_size, replace=False)
        try:
            candidate = compute_camera_resection(points_2d_h[:, sample], points_3d_h[:, sample])
            errors = reprojection_errors(candidate, points_3d_h, points_2d)
        except np.linalg.LinAlgError:
            continue

        if not np.all(np.isfinite(errors)):
            continue

        inliers = errors < threshold_px
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 6:
        raise RuntimeError("Resection RANSAC failed to find enough inliers.")

    camera = compute_camera_resection(points_2d_h[:, best_inliers], points_3d_h[:, best_inliers])
    errors = reprojection_errors(camera, points_3d_h, points_2d)
    refined = errors < threshold_px

    if refined.sum() >= 6:
        camera = compute_camera_resection(points_2d_h[:, refined], points_3d_h[:, refined])
        best_inliers = refined

    return camera, best_inliers

