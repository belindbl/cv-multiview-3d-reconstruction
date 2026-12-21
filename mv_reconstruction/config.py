from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

StereoMethod = Literal["zncc", "sgbm", "ssd"]


@dataclass(frozen=True)
class PipelineConfig:
    image_dir: Path = Path("figures")
    output_dir: Path = Path("outputs")
    image_names: tuple[str, str, str] = ("001.jpg", "002.jpg", "003.jpg")
    max_features: int = 8000
    ratio_test: float = 0.75
    mutual_matching: bool = False
    ransac_threshold_px: float = 1.0
    stereo_method: StereoMethod = "zncc"
    patch_sizes: tuple[int, ...] = (7, 11, 19)
    max_disparity: int = 64
    auto_disparity_range: bool = True
    disparity_margin: int = 24
    lrc_threshold_px: float = 1.5
    zncc_max_cost: float = 0.35
    subpixel_refinement: bool = True
    sgbm_block_size: int = 7
    random_seed: int = 7
    resection_threshold_px: float = 8.0
    resection_max_iter: int = 1200
    rof_tv_weight: float = 5.0
    rof_tolerance: float = 0.02
    rof_weight_sweep: tuple[float, ...] = (2.0, 5.0, 15.0)
    show_plots: bool = False
    view_3d: bool = False
    save_plots: bool = True
    figure_dpi: int = 140

    @property
    def image_paths(self) -> tuple[Path, Path, Path]:
        return tuple(self.image_dir / name for name in self.image_names)


@dataclass
class PipelineSummary:
    stereo_method: str = "zncc"
    feature_counts: dict[int, int] = field(default_factory=dict)
    raw_matches: dict[str, int] = field(default_factory=dict)
    inlier_matches: dict[str, int] = field(default_factory=dict)
    pose_inliers_01: int = 0
    triangulated_points: int = 0
    correspondences_2d_3d: int = 0
    resection_inliers: int = 0
    resection_error_mean: float = 0.0
    resection_error_median: float = 0.0
    resection_error_p90: float = 0.0
    rectified: bool = False
    rectification_metrics: dict[str, float] = field(default_factory=dict)
    disparity_range: tuple[int, int] = (-64, 64)
    disparity_stats: dict[int, dict[str, float]] = field(default_factory=dict)
    rof_stats: dict[int, dict[str, float]] = field(default_factory=dict)
    sgbm_stats: dict[str, float] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
