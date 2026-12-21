from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from mv_reconstruction.features import Features
from mv_reconstruction.geometry import camera_center


class FigureWriter:
    def __init__(self, output_dir: Path, save: bool, show: bool, dpi: int) -> None:
        self.output_dir = output_dir
        self.save = save
        self.show = show
        self.dpi = dpi
        self.outputs: list[str] = []

        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def finish(self, filename: str) -> None:
        if self.save:
            path = self.output_dir / filename
            plt.savefig(path, dpi=self.dpi, bbox_inches="tight")
            self.outputs.append(str(path))
        if self.show:
            plt.show()
        plt.close()


def _disparity_cmap():
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="#1b1f26")
    return cmap


def _robust_limits(values: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    valid_values = values[valid & np.isfinite(values)]
    if valid_values.size == 0:
        return (0.0, 1.0)
    low, high = np.percentile(valid_values, [2, 98])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def _imshow_disparity(
    axis: plt.Axes,
    disparity: np.ndarray,
    valid: np.ndarray,
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    if vmin is None or vmax is None:
        vmin, vmax = _robust_limits(disparity, valid)
    masked = np.ma.masked_where(~(valid & np.isfinite(disparity)), disparity)
    image = axis.imshow(masked, cmap=_disparity_cmap(), vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.axis("off")
    colorbar = plt.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    colorbar.set_label("Disparity (px)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)


def plot_input_views(images: dict[int, np.ndarray], writer: FigureWriter) -> None:
    _, axes = plt.subplots(1, len(images), figsize=(13, 4))
    for index, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(images[index], cmap="gray")
        ax.set_title(f"Image {index}")
        ax.axis("off")
    plt.tight_layout()
    writer.finish("input_views.png")


def plot_matches(
    image_a: np.ndarray,
    image_b: np.ndarray,
    features_a: Features,
    features_b: Features,
    matches: list[cv2.DMatch],
    title: str,
    filename: str,
    writer: FigureWriter,
    max_matches: int = 120,
) -> None:
    shown = sorted(matches, key=lambda match: match.distance)[:max_matches]
    drawn = cv2.drawMatches(
        image_a,
        features_a.keypoints,
        image_b,
        features_b.keypoints,
        shown,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    plt.figure(figsize=(13, 6))
    plt.imshow(drawn, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    writer.finish(filename)


def plot_resection(
    image: np.ndarray,
    observed: np.ndarray,
    projected: np.ndarray,
    writer: FigureWriter,
) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(image, cmap="gray")
    plt.scatter(observed[:, 0], observed[:, 1], s=14, c="tab:blue", label="observed")
    plt.scatter(projected[:, 0], projected[:, 1], s=10, c="tab:red", marker="x", label="reprojected")
    plt.title("Image 2 resection: observed and reprojected points")
    plt.legend(loc="lower right")
    plt.axis("off")
    plt.tight_layout()
    writer.finish("image2_resection.png")


def _prepare_upright_sparse_points(
    points_3d: np.ndarray,
    point_colors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    points = points_3d[:, :3]
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    colors = point_colors[finite] if point_colors is not None else None

    if len(points) >= 10:
        low, high = np.percentile(points, [2, 98], axis=0)
        keep = np.all((points >= low) & (points <= high), axis=1)
        if np.any(keep):
            points = points[keep]
            if colors is not None:
                colors = colors[keep]

    # Map OpenCV camera frame (X right, Y down, Z forward) to upright scene axes (X right, Z forward, -Y up).
    upright = np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])
    return upright, colors


def write_point_cloud_ply(
    path: Path,
    points_3d: np.ndarray,
    point_colors: np.ndarray | None = None,
) -> Path:
    """Export upright sparse 3D points (and optional RGB colors) to an ASCII PLY file."""
    upright, colors = _prepare_upright_sparse_points(points_3d, point_colors)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_color = colors is not None and len(colors) == len(upright)

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(upright)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_color:
        header.extend(["property uchar red", "property uchar green", "property uchar blue"])
    header.append("end_header")

    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(header) + "\n")
        if has_color:
            rgb = np.clip(np.round(colors), 0, 255).astype(np.uint8)
            for (x, y, z), (r, g, b) in zip(upright, rgb):
                handle.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for x, y, z in upright:
                handle.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    return path


def plot_sparse_reconstruction(
    points_3d: np.ndarray,
    cameras: dict[str, np.ndarray],
    writer: FigureWriter,
    point_colors: np.ndarray | None = None,
) -> None:
    centers = {name: camera_center(camera) for name, camera in cameras.items()}
    upright, colors = _prepare_upright_sparse_points(points_3d, point_colors)
    pts_x, pts_y, pts_z = upright[:, 0], upright[:, 1], upright[:, 2]

    figure = plt.figure(figsize=(8, 7))
    axis = figure.add_subplot(111, projection="3d")
    if colors is not None:
        axis.scatter(pts_x, pts_y, pts_z, s=7, c=np.clip(colors / 255.0, 0.0, 1.0), alpha=0.85, label=f"3D points ({len(upright)})")
    else:
        axis.scatter(pts_x, pts_y, pts_z, s=7, c=pts_z, cmap="viridis", alpha=0.8, label=f"3D points ({len(upright)})")

    all_coords = [upright]
    for name, center in centers.items():
        cx, cy, cz = center[0], center[2], -center[1]
        all_coords.append(np.array([[cx, cy, cz]]))
        axis.scatter(cx, cy, cz, s=80, label=name)
        axis.text(cx, cy, cz + 0.08, name)

    stacked = np.vstack(all_coords)
    spans = np.ptp(stacked, axis=0)
    axis.set_box_aspect(np.maximum(spans, 1e-3))
    axis.view_init(elev=20, azim=-60)

    axis.set_title(f"Triangulated 3D points ({len(upright)}) and camera centers")
    axis.set_xlabel("X (right)")
    axis.set_ylabel("Z (depth)")
    axis.set_zlabel("-Y (height)")
    axis.legend()
    plt.tight_layout()
    writer.finish("sparse_reconstruction.png")


def show_sparse_reconstruction_pyvista(
    points_3d: np.ndarray,
    cameras: dict[str, np.ndarray],
    point_colors: np.ndarray | None = None,
    *,
    off_screen: bool = False,
    screenshot: Path | None = None,
) -> None:
    """Open an interactive PyVista 3D window to rotate and inspect the sparse reconstruction."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError(
            "PyVista is not installed. Run `uv sync --group viewer` to enable --view-3d."
        ) from exc

    upright, colors = _prepare_upright_sparse_points(points_3d, point_colors)
    cloud = pv.PolyData(upright.astype(np.float32))

    plotter = pv.Plotter(off_screen=off_screen, window_size=(1200, 820))
    plotter.set_background("#151922")

    if colors is not None:
        cloud["rgb"] = np.clip(np.round(colors), 0, 255).astype(np.uint8)
        plotter.add_mesh(cloud, scalars="rgb", rgb=True, render_points_as_spheres=True, point_size=7.0)
    else:
        cloud["height"] = upright[:, 2].astype(np.float32)
        plotter.add_mesh(cloud, scalars="height", cmap="viridis", render_points_as_spheres=True, point_size=7.0)

    cam_palette = ["#38bdf8", "#fb923c", "#4ade80", "#f472b6"]
    scene_center = np.median(upright, axis=0) if len(upright) else np.array([0.0, 2.5, 0.0])
    cam_coords: list[np.ndarray] = []
    cam_names: list[str] = []

    for index, (name, camera) in enumerate(cameras.items()):
        center = camera_center(camera)
        pos = np.array([center[0], center[2], -center[1]], dtype=np.float64)
        cam_coords.append(pos)
        cam_names.append(name)

        color = cam_palette[index % len(cam_palette)]
        plotter.add_mesh(pv.Sphere(radius=0.055, center=pos), color=color)

        ray = scene_center - pos
        ray_norm = np.linalg.norm(ray)
        if ray_norm > 1e-6:
            tip = pos + 0.45 * (ray / ray_norm)
            plotter.add_mesh(pv.Line(pos, tip), color=color, line_width=2.5)

    if cam_coords:
        plotter.add_point_labels(
            np.asarray(cam_coords),
            cam_names,
            font_size=14,
            text_color="white",
            point_size=0,
            shape_opacity=0.45,
            always_visible=True,
        )

    plotter.add_axes(xlabel="X (right)", ylabel="Z (depth)", zlabel="-Y (height)", color="white")
    plotter.add_text(
        f"Sparse 3D Reconstruction ({len(upright)} points) - drag to rotate, scroll to zoom",
        position="upper_left",
        font_size=10,
        color="white",
    )

    # Position the viewer behind the camera arc looking toward the upright facade.
    eye = np.array([scene_center[0] - 0.6, -2.4, scene_center[2] + 0.9])
    plotter.camera_position = [tuple(eye), tuple(scene_center), (0.0, 0.0, 1.0)]

    if screenshot is not None:
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        plotter.show(screenshot=str(screenshot))
    else:
        plotter.show()


def plot_rectified_pair(
    left: np.ndarray,
    right: np.ndarray,
    writer: FigureWriter,
    vertical_error_median: float | None = None,
) -> None:
    pair = np.hstack([left, right])
    plt.figure(figsize=(13, 5))
    plt.imshow(pair, cmap="gray")

    for y_pos in np.linspace(70, left.shape[0] - 70, 7):
        plt.axhline(y_pos, color="yellow", linewidth=0.7, alpha=0.7)

    title = "Rectified stereo pair"
    if vertical_error_median is not None:
        title += f" (median vertical epipolar error: {vertical_error_median:.2f} px)"
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    writer.finish("rectified_pair.png")


def plot_disparities(
    disparities: dict[int, tuple[np.ndarray, np.ndarray]],
    writer: FigureWriter,
    method_label: str = "ZNCC",
    stats: dict[int, dict[str, float]] | None = None,
) -> None:
    _, axes = plt.subplots(1, len(disparities), figsize=(5.2 * len(disparities), 4.2))
    for axis, (patch, (disparity, valid)) in zip(np.atleast_1d(axes), disparities.items()):
        title = f"{method_label} disparity {patch}x{patch}"
        if stats and patch in stats:
            med_err = stats[patch].get("sparse_median_ae_px")
            w2 = stats[patch].get("sparse_within_2px")
            if med_err is not None and w2 is not None:
                title += f"\nmed err={med_err:.2f}px, <2px={w2:.0%}"
        _imshow_disparity(axis, disparity, valid, title)
    plt.tight_layout()
    writer.finish("disparities.png")


def plot_rof_disparities(
    disparities: dict[int, tuple[np.ndarray, np.ndarray]],
    rof_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    writer: FigureWriter,
    method_label: str = "ZNCC",
) -> None:
    rows = len(disparities)
    _, axes = plt.subplots(rows, 2, figsize=(10.5, 3.8 * rows))
    axes_2d = np.atleast_2d(axes)

    for row, (patch, (disparity, valid)) in enumerate(disparities.items()):
        smoothed, rof_valid = rof_maps[patch]
        vmin, vmax = _robust_limits(disparity, valid)
        _imshow_disparity(axes_2d[row, 0], disparity, valid, f"Raw {method_label} {patch}x{patch}", vmin=vmin, vmax=vmax)
        _imshow_disparity(axes_2d[row, 1], smoothed, rof_valid, f"ROF smoothed {patch}x{patch}", vmin=vmin, vmax=vmax)

    plt.tight_layout()
    writer.finish("rof_disparities.png")


def plot_rof_weight_sweep(
    raw_disparity: np.ndarray,
    valid: np.ndarray,
    valid_region: np.ndarray,
    smoothed_by_weight: dict[float, tuple[np.ndarray, int, float]],
    writer: FigureWriter,
    patch_size: int = 11,
    method_label: str = "ZNCC",
) -> None:
    cols = len(smoothed_by_weight) + 1
    _, axes = plt.subplots(1, cols, figsize=(4.3 * cols, 4.0))
    axes_1d = np.atleast_1d(axes)
    vmin, vmax = _robust_limits(raw_disparity, valid)

    _imshow_disparity(axes_1d[0], raw_disparity, valid, f"Raw {method_label} {patch_size}x{patch_size}", vmin=vmin, vmax=vmax)

    for index, (weight, (smoothed, iterations, misfit_rms)) in enumerate(smoothed_by_weight.items(), start=1):
        _imshow_disparity(
            axes_1d[index],
            smoothed,
            valid_region,
            f"TV weight={weight:g}\niter={iterations}, RMS={misfit_rms:.2f}",
            vmin=vmin,
            vmax=vmax,
        )

    plt.tight_layout()
    writer.finish("rof_weight_sweep.png")


def plot_stereo_comparison(
    rect_left: np.ndarray,
    block_disp: np.ndarray,
    block_valid: np.ndarray,
    rof_disp: np.ndarray,
    rof_valid: np.ndarray,
    sgbm_disp: np.ndarray,
    sgbm_valid: np.ndarray,
    writer: FigureWriter,
    block_label: str,
    block_stats: dict[str, float],
    rof_stats: dict[str, float],
    sgbm_stats: dict[str, float],
) -> None:
    _, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    vmin, vmax = _robust_limits(sgbm_disp, sgbm_valid) if np.any(sgbm_valid) else _robust_limits(block_disp, block_valid)

    axes[0].imshow(rect_left, cmap="gray")
    axes[0].set_title("Rectified left view")
    axes[0].axis("off")

    _imshow_disparity(
        axes[1],
        block_disp,
        block_valid,
        f"{block_label}\nmed={block_stats['sparse_median_ae_px']:.2f}px, <2px={block_stats['sparse_within_2px']:.0%}",
        vmin=vmin,
        vmax=vmax,
    )
    _imshow_disparity(
        axes[2],
        rof_disp,
        rof_valid,
        f"{block_label} + ROF\nmed={rof_stats['sparse_median_ae_px']:.2f}px, <2px={rof_stats['sparse_within_2px']:.0%}",
        vmin=vmin,
        vmax=vmax,
    )
    _imshow_disparity(
        axes[3],
        sgbm_disp,
        sgbm_valid,
        f"SGBM (3-way)\nmed={sgbm_stats['sparse_median_ae_px']:.2f}px, <2px={sgbm_stats['sparse_within_2px']:.0%}",
        vmin=vmin,
        vmax=vmax,
    )

    plt.tight_layout()
    writer.finish("stereo_comparison.png")
