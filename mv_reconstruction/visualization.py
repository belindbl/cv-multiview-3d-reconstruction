from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from mv_reconstruction.features import Features
from mv_reconstruction.geometry import camera_center
from mv_reconstruction.stereo import normalize_for_display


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


def plot_sparse_reconstruction(
    points_3d: np.ndarray,
    cameras: dict[str, np.ndarray],
    writer: FigureWriter,
) -> None:
    centers = {name: camera_center(camera) for name, camera in cameras.items()}
    points = points_3d[:, :3]
    points = points[np.all(np.isfinite(points), axis=1)]
    low, high = np.percentile(points, [2, 98], axis=0)
    points_plot = points[np.all((points >= low) & (points <= high), axis=1)]

    figure = plt.figure(figsize=(8, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(points_plot[:, 0], points_plot[:, 1], points_plot[:, 2], s=5, c="black", alpha=0.65, label="3D points")

    for name, center in centers.items():
        axis.scatter(center[0], center[1], center[2], s=70, label=name)
        axis.text(center[0], center[1], center[2], name)

    axis.set_title("Triangulated 3D points and camera centers")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_zlabel("Z")
    axis.legend()
    plt.tight_layout()
    writer.finish("sparse_reconstruction.png")


def plot_rectified_pair(left: np.ndarray, right: np.ndarray, writer: FigureWriter) -> None:
    pair = np.hstack([left, right])
    plt.figure(figsize=(13, 5))
    plt.imshow(pair, cmap="gray")

    for y_pos in np.linspace(70, left.shape[0] - 70, 7):
        plt.axhline(y_pos, color="yellow", linewidth=0.7, alpha=0.7)

    plt.title("Rectified stereo pair")
    plt.axis("off")
    plt.tight_layout()
    writer.finish("rectified_pair.png")


def plot_disparities(
    disparities: dict[int, tuple[np.ndarray, np.ndarray]],
    writer: FigureWriter,
) -> None:
    _, axes = plt.subplots(1, len(disparities), figsize=(14, 4))
    for axis, (patch, (disparity, valid)) in zip(np.atleast_1d(axes), disparities.items()):
        axis.imshow(normalize_for_display(disparity, valid), cmap="magma")
        axis.set_title(f"SSD disparity {patch}x{patch}")
        axis.axis("off")
    plt.tight_layout()
    writer.finish("ssd_disparities.png")


def plot_rof_disparities(
    disparities: dict[int, tuple[np.ndarray, np.ndarray]],
    rof_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    writer: FigureWriter,
) -> None:
    _, axes = plt.subplots(len(disparities), 2, figsize=(9, 11))

    for row, (patch, (disparity, valid)) in enumerate(disparities.items()):
        smoothed, _ = rof_maps[patch]
        axes[row, 0].imshow(normalize_for_display(disparity, valid), cmap="magma")
        axes[row, 0].set_title(f"Raw SSD {patch}x{patch}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(normalize_for_display(smoothed, valid), cmap="magma")
        axes[row, 1].set_title(f"ROF smoothed {patch}x{patch}")
        axes[row, 1].axis("off")

    plt.tight_layout()
    writer.finish("rof_disparities.png")


def plot_rof_weight_sweep(
    raw_disparity: np.ndarray,
    valid: np.ndarray,
    smoothed_by_weight: dict[float, tuple[np.ndarray, int, float]],
    writer: FigureWriter,
) -> None:
    _, axes = plt.subplots(1, len(smoothed_by_weight) + 1, figsize=(15, 4))

    axes[0].imshow(normalize_for_display(raw_disparity, valid), cmap="magma")
    axes[0].set_title("Raw SSD 11x11")
    axes[0].axis("off")

    for index, (weight, (smoothed, iterations, misfit_rms)) in enumerate(smoothed_by_weight.items(), start=1):
        axes[index].imshow(normalize_for_display(smoothed, valid), cmap="magma")
        axes[index].set_title(f"TV weight={weight:g}\niter={iterations}, RMS={misfit_rms:.3f}")
        axes[index].axis("off")

    plt.tight_layout()
    writer.finish("rof_weight_sweep.png")

