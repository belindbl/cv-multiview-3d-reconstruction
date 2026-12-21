from __future__ import annotations

import numpy as np

from mv_reconstruction.geometry import (
    camera_center,
    compute_camera_resection,
    compute_fundamental_normalized,
    homogeneous,
    project,
    reprojection_errors,
    triangulate_points,
)


def test_triangulation_and_camera_resection_round_trip() -> None:
    rng = np.random.default_rng(12)
    points_3d = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, 40),
            rng.uniform(-1.5, 1.5, 40),
            rng.uniform(4.0, 9.0, 40),
            np.ones(40),
        ]
    )

    k = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    p1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    p2 = np.hstack([np.eye(3), np.array([[-1.0], [0.0], [0.0]])])

    pts1_norm = project(p1, points_3d.T)
    pts2_norm = project(p2, points_3d.T)
    triangulated = triangulate_points(pts1_norm, pts2_norm, p1, p2)
    assert np.max(np.abs(triangulated[:, :3] - points_3d[:, :3])) < 1e-6

    angle = np.deg2rad(12.0)
    r3 = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    t3 = np.array([[0.5], [-0.2], [0.1]])
    p3_true = k @ np.hstack([r3, t3])
    pts3_obs = project(p3_true, points_3d.T)

    p3_est = compute_camera_resection(homogeneous(pts3_obs), points_3d.T)
    errors = reprojection_errors(p3_est, points_3d.T, pts3_obs)
    assert float(np.max(errors)) < 1e-5
    assert np.allclose(camera_center(p3_est), camera_center(p3_true), atol=1e-5)


def test_normalized_eight_point_satisfies_epipolar_constraint() -> None:
    rng = np.random.default_rng(7)
    points_3d = np.column_stack(
        [
            rng.uniform(-3.0, 3.0, 30),
            rng.uniform(-2.0, 2.0, 30),
            rng.uniform(5.0, 12.0, 30),
            np.ones(30),
        ]
    )
    k = np.array([[900.0, 0.0, 500.0], [0.0, 900.0, 350.0], [0.0, 0.0, 1.0]])
    p1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p2 = k @ np.hstack([np.eye(3), np.array([[-0.8], [0.1], [0.05]])])

    x1 = homogeneous(project(p1, points_3d.T))
    x2 = homogeneous(project(p2, points_3d.T))
    fundamental = compute_fundamental_normalized(x1, x2)

    residuals = np.abs(np.sum(x2 * (fundamental @ x1), axis=0))
    assert float(np.max(residuals)) < 1e-6
