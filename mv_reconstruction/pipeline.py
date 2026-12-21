from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from mv_reconstruction.config import PipelineConfig, PipelineSummary
from mv_reconstruction.features import match_features, match_points, sift_extract
from mv_reconstruction.geometry import (
    compute_epipole,
    compute_fundamental_normalized,
    homogeneous,
    normalize_image_points,
    project,
    ransac_camera_resection,
    recover_relative_pose,
    reprojection_errors,
    simple_calibration,
    triangulate_points,
)
from mv_reconstruction.io import load_grayscale_images
from mv_reconstruction.stereo import (
    close_small_holes_mask,
    compute_disparity,
    denoise_rof,
    estimate_disparity_range,
    evaluate_disparity_against_sparse,
    rectify_pair,
    sgbm_disparity,
)
from mv_reconstruction.visualization import (
    FigureWriter,
    plot_disparities,
    plot_input_views,
    plot_matches,
    plot_rectified_pair,
    plot_resection,
    plot_rof_disparities,
    plot_rof_weight_sweep,
    plot_sparse_reconstruction,
    plot_stereo_comparison,
    show_sparse_reconstruction_pyvista,
    write_point_cloud_ply,
)


def _disparity_metrics(
    disparity: np.ndarray,
    valid: np.ndarray,
    valid_region: np.ndarray,
    points_left: np.ndarray,
    points_right: np.ndarray,
    homography_left: np.ndarray,
    homography_right: np.ndarray,
) -> dict[str, float]:
    valid_disparity = disparity[valid]
    region_pixels = max(int(valid_region.sum()), 1)
    stats: dict[str, float] = {
        "valid_pixels": int(valid.sum()),
        "valid_fraction": float(valid.sum() / region_pixels),
        "median": float(np.median(valid_disparity)) if valid_disparity.size else 0.0,
        "std": float(np.std(valid_disparity)) if valid_disparity.size else 0.0,
    }
    stats.update(
        evaluate_disparity_against_sparse(
            disparity,
            valid,
            points_left,
            points_right,
            homography_left,
            homography_right,
        )
    )
    return stats


def run_pipeline(config: PipelineConfig) -> PipelineSummary:
    cv2.setRNGSeed(config.random_seed)

    summary = PipelineSummary(stereo_method=config.stereo_method)
    writer = FigureWriter(config.output_dir, config.save_plots, config.show_plots, config.figure_dpi)

    images = load_grayscale_images(config.image_paths)
    plot_input_views(images, writer)

    features = {index: sift_extract(image, config.max_features) for index, image in images.items()}
    matches_01 = match_features(
        features[0].descriptors,
        features[1].descriptors,
        config.ratio_test,
        mutual_check=config.mutual_matching,
    )
    matches_02 = match_features(
        features[0].descriptors,
        features[2].descriptors,
        config.ratio_test,
        mutual_check=config.mutual_matching,
    )

    summary.feature_counts = {index: len(feature.keypoints) for index, feature in features.items()}
    summary.raw_matches = {"0-1": len(matches_01), "0-2": len(matches_02)}

    plot_matches(images[0], images[1], features[0], features[1], matches_01, "Raw SIFT matches: Image 0 to Image 1", "raw_matches_01.png", writer)
    plot_matches(images[0], images[2], features[0], features[2], matches_02, "Raw SIFT matches: Image 0 to Image 2", "raw_matches_02.png", writer)

    points0, points1 = match_points(matches_01, features[0], features[1])
    fundamental_cv, mask01 = cv2.findFundamentalMat(
        points0,
        points1,
        cv2.FM_RANSAC,
        config.ransac_threshold_px,
        0.99,
    )
    if fundamental_cv is None or mask01 is None:
        raise RuntimeError("Fundamental matrix estimation failed.")

    mask01 = mask01.ravel().astype(bool)
    points0_in = points0[mask01]
    points1_in = points1[mask01]
    inlier_matches_01 = [match for match, keep in zip(matches_01, mask01) if keep]
    summary.inlier_matches["0-1"] = len(inlier_matches_01)

    fundamental_solem = compute_fundamental_normalized(homogeneous(points0_in), homogeneous(points1_in))
    epipole0 = compute_epipole(fundamental_solem)

    plot_matches(
        images[0],
        images[1],
        features[0],
        features[1],
        inlier_matches_01,
        "RANSAC inlier matches: Image 0 to Image 1",
        "inlier_matches_01.png",
        writer,
    )

    calibration = simple_calibration(images[0].shape)
    rotation, translation, pose_mask = recover_relative_pose(
        fundamental_cv,
        points0_in,
        points1_in,
        calibration,
    )

    if pose_mask.sum() >= 8:
        points0_pose = points0_in[pose_mask]
        points1_pose = points1_in[pose_mask]
        inlier_matches_01_pose = [match for match, keep in zip(inlier_matches_01, pose_mask) if keep]
    else:
        points0_pose = points0_in
        points1_pose = points1_in
        inlier_matches_01_pose = inlier_matches_01

    camera1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    camera2 = np.hstack([rotation, translation])
    points0_norm = normalize_image_points(points0_pose, calibration)
    points1_norm = normalize_image_points(points1_pose, calibration)
    points_3d = triangulate_points(points0_norm, points1_norm, camera1, camera2)

    finite = np.all(np.isfinite(points_3d), axis=1)
    depth1 = points_3d[:, 2]
    depth2 = (rotation @ points_3d[:, :3].T + translation).T[:, 2]
    reproj_err0 = reprojection_errors(calibration @ camera1, points_3d.T, points0_pose)
    reproj_err1 = reprojection_errors(calibration @ camera2, points_3d.T, points1_pose)
    in_front = finite & (depth1 > 0) & (depth2 > 0) & (reproj_err0 < 2.0) & (reproj_err1 < 2.0)

    if in_front.sum() >= 8:
        points_3d = points_3d[in_front]
        points0_pose = points0_pose[in_front]
        points1_pose = points1_pose[in_front]
        inlier_matches_01_pose = [match for match, keep in zip(inlier_matches_01_pose, in_front) if keep]

    summary.pose_inliers_01 = len(points0_pose)
    summary.triangulated_points = int(points_3d.shape[0])

    points0_02, points2_all = match_points(matches_02, features[0], features[2])
    _, mask02 = cv2.findFundamentalMat(
        points0_02,
        points2_all,
        cv2.FM_RANSAC,
        config.ransac_threshold_px,
        0.99,
    )
    mask02 = np.ones(len(matches_02), dtype=bool) if mask02 is None else mask02.ravel().astype(bool)
    inlier_matches_02 = [match for match, keep in zip(matches_02, mask02) if keep]
    summary.inlier_matches["0-2"] = len(inlier_matches_02)

    triangulated_by_keypoint0 = {match.queryIdx: index for index, match in enumerate(inlier_matches_01_pose)}
    points_3d_for_image2 = []
    points2 = []

    for match in inlier_matches_02:
        point_index = triangulated_by_keypoint0.get(match.queryIdx)
        if point_index is None:
            continue
        points_3d_for_image2.append(points_3d[point_index])
        points2.append(features[2].keypoints[match.trainIdx].pt)

    points_3d_for_image2 = np.asarray(points_3d_for_image2, dtype=float)
    points2 = np.asarray(points2, dtype=float)
    summary.correspondences_2d_3d = len(points2)

    if len(points2) < 6:
        raise RuntimeError("Not enough shared 2D-3D correspondences for image 2 resection.")

    plot_matches(
        images[0],
        images[2],
        features[0],
        features[2],
        inlier_matches_02,
        "RANSAC inlier matches: Image 0 to Image 2",
        "inlier_matches_02.png",
        writer,
    )

    camera3, inliers3 = ransac_camera_resection(
        points2,
        points_3d_for_image2,
        sample_size=8,
        threshold_px=config.resection_threshold_px,
        max_iter=config.resection_max_iter,
        random_seed=config.random_seed,
    )
    points_3d_image2_in = points_3d_for_image2[inliers3]
    points2_in = points2[inliers3]
    projected3 = project(camera3, points_3d_image2_in.T)
    errors3 = reprojection_errors(camera3, points_3d_image2_in.T, points2_in)

    summary.resection_inliers = int(inliers3.sum())
    summary.resection_error_mean = float(errors3.mean())
    summary.resection_error_median = float(np.median(errors3))
    summary.resection_error_p90 = float(np.percentile(errors3, 90))

    # Orient camera3 sign consistently and triangulate additional (0, 2) correspondences.
    if np.median((camera3 @ points_3d_image2_in.T)[2]) < 0:
        camera3 = -camera3

    all_points_3d = points_3d
    all_points0_uv = points0_pose
    extra_matches_02 = [match for match in inlier_matches_02 if match.queryIdx not in triangulated_by_keypoint0]
    if extra_matches_02:
        points0_extra, points2_extra = match_points(extra_matches_02, features[0], features[2])
        extra_3d = triangulate_points(points0_extra, points2_extra, calibration @ camera1, camera3)
        extra_finite = np.all(np.isfinite(extra_3d), axis=1)
        extra_depth1 = extra_3d[:, 2]
        extra_depth3 = (camera3 @ extra_3d.T)[2]
        extra_err0 = reprojection_errors(calibration @ camera1, extra_3d.T, points0_extra)
        extra_err2 = reprojection_errors(camera3, extra_3d.T, points2_extra)
        extra_good = (
            extra_finite
            & (extra_depth1 > 0)
            & (extra_depth3 > 0)
            & (extra_err0 < 2.0)
            & (extra_err2 < 2.0)
        )
        if np.any(extra_good):
            all_points_3d = np.vstack([points_3d, extra_3d[extra_good]])
            all_points0_uv = np.vstack([points0_pose, points0_extra[extra_good]])

    summary.triangulated_points = int(all_points_3d.shape[0])

    color_image0 = cv2.imread(str(config.image_paths[0]), cv2.IMREAD_COLOR)
    point_colors: np.ndarray | None = None
    if color_image0 is not None:
        rgb0 = cv2.cvtColor(color_image0, cv2.COLOR_BGR2RGB)
        height0, width0 = rgb0.shape[:2]
        xs0 = np.clip(np.round(all_points0_uv[:, 0]).astype(int), 0, width0 - 1)
        ys0 = np.clip(np.round(all_points0_uv[:, 1]).astype(int), 0, height0 - 1)
        point_colors = rgb0[ys0, xs0]

    cameras = {"P1": camera1, "P2": camera2, "P3": camera3}
    plot_resection(images[2], points2_in, projected3, writer)
    plot_sparse_reconstruction(all_points_3d, cameras, writer, point_colors=point_colors)
    ply_path = write_point_cloud_ply(config.output_dir / "sparse_reconstruction.ply", all_points_3d, point_colors)
    writer.outputs.append(str(ply_path))

    rect = rectify_pair(images[0], images[1], points0_in, points1_in, fundamental_cv)
    summary.rectified = rect.rectified
    summary.rectification_metrics = {
        "vertical_error_mean_px": rect.vertical_error_mean,
        "vertical_error_median_px": rect.vertical_error_median,
        "vertical_error_p90_px": rect.vertical_error_p90,
        "valid_left_fraction": float(rect.valid_left.mean()),
        "valid_right_fraction": float(rect.valid_right.mean()),
    }
    plot_rectified_pair(rect.left, rect.right, writer, vertical_error_median=rect.vertical_error_median)

    if config.auto_disparity_range and rect.rectified:
        min_disp, max_disp = estimate_disparity_range(
            points0_in,
            points1_in,
            rect.homography_left,
            rect.homography_right,
            max_disparity=config.max_disparity,
            margin=config.disparity_margin,
        )
    else:
        min_disp, max_disp = (-config.max_disparity, config.max_disparity)
    summary.disparity_range = (min_disp, max_disp)

    method_label = config.stereo_method.upper()
    disparities: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for patch_size in config.patch_sizes:
        disparity, valid = compute_disparity(
            config.stereo_method,
            rect.left,
            rect.right,
            patch_size,
            min_disp,
            max_disp,
            valid_left=rect.valid_left,
            valid_right=rect.valid_right,
            lrc_threshold_px=config.lrc_threshold_px,
            zncc_max_cost=config.zncc_max_cost,
            subpixel=config.subpixel_refinement,
        )
        disparities[patch_size] = (disparity, valid)
        summary.disparity_stats[patch_size] = _disparity_metrics(
            disparity,
            valid,
            rect.valid_left,
            points0_in,
            points1_in,
            rect.homography_left,
            rect.homography_right,
        )

    plot_disparities(disparities, writer, method_label=method_label, stats=summary.disparity_stats)

    rof_maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for patch_size, (disparity, valid) in disparities.items():
        smoothed, _, iterations, misfit_rms = denoise_rof(
            disparity,
            tv_weight=config.rof_tv_weight,
            tolerance=config.rof_tolerance,
            valid=valid,
        )
        rof_valid = close_small_holes_mask(valid, rect.valid_left)
        rof_maps[patch_size] = (smoothed, rof_valid)

        rof_entry: dict[str, float] = {
            "iterations": int(iterations),
            "disparity_misfit_rms": float(misfit_rms),
        }
        rof_entry.update(
            _disparity_metrics(
                smoothed,
                rof_valid,
                rect.valid_left,
                points0_in,
                points1_in,
                rect.homography_left,
                rect.homography_right,
            )
        )
        summary.rof_stats[patch_size] = rof_entry

    plot_rof_disparities(disparities, rof_maps, writer, method_label=method_label)

    sweep_patch = 11 if 11 in disparities else config.patch_sizes[0]
    sweep_disparity, sweep_valid = disparities[sweep_patch]
    sweep_maps: dict[float, tuple[np.ndarray, int, float]] = {}

    for weight in config.rof_weight_sweep:
        smoothed, _, iterations, misfit_rms = denoise_rof(
            sweep_disparity,
            tv_weight=weight,
            tolerance=config.rof_tolerance,
            valid=sweep_valid,
        )
        sweep_maps[weight] = (smoothed, int(iterations), float(misfit_rms))

    plot_rof_weight_sweep(
        sweep_disparity,
        sweep_valid,
        rof_maps[sweep_patch][1],
        sweep_maps,
        writer,
        patch_size=sweep_patch,
        method_label=method_label,
    )

    sgbm_disp, sgbm_valid = sgbm_disparity(
        rect.left,
        rect.right,
        config.sgbm_block_size,
        min_disp,
        max_disp,
        valid_left=rect.valid_left,
        valid_right=rect.valid_right,
        lrc_threshold_px=config.lrc_threshold_px,
    )
    summary.sgbm_stats = _disparity_metrics(
        sgbm_disp,
        sgbm_valid,
        rect.valid_left,
        points0_in,
        points1_in,
        rect.homography_left,
        rect.homography_right,
    )
    plot_stereo_comparison(
        rect.left,
        sweep_disparity,
        sweep_valid,
        rof_maps[sweep_patch][0],
        rof_maps[sweep_patch][1],
        sgbm_disp,
        sgbm_valid,
        writer,
        block_label=f"{method_label} {sweep_patch}x{sweep_patch}",
        block_stats=summary.disparity_stats[sweep_patch],
        rof_stats=summary.rof_stats[sweep_patch],
        sgbm_stats=summary.sgbm_stats,
    )

    summary.outputs = writer.outputs
    _write_summary(config.output_dir, summary, calibration, fundamental_cv, fundamental_solem, epipole0)
    summary.outputs.append(str(config.output_dir / "summary.json"))

    if config.view_3d:
        show_sparse_reconstruction_pyvista(all_points_3d, cameras, point_colors=point_colors)

    return summary


def _write_summary(
    output_dir: Path,
    summary: PipelineSummary,
    calibration: np.ndarray,
    fundamental_cv: np.ndarray,
    fundamental_solem: np.ndarray,
    epipole0: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = asdict(summary)
    payload["calibration"] = calibration.tolist()
    payload["fundamental_cv"] = fundamental_cv.tolist()
    payload["fundamental_solem_normalized_eight_point"] = fundamental_solem.tolist()
    payload["epipole_image_0"] = epipole0.tolist()

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
