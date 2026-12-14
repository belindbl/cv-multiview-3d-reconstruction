from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the multi-view stereo reconstruction pipeline.")
    parser.add_argument("--image-dir", type=Path, default=Path("figures"), help="Directory containing 001.jpg, 002.jpg, and 003.jpg.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory where figures and summary.json are written.")
    parser.add_argument("--max-features", type=int, default=2500, help="Maximum SIFT features per image.")
    parser.add_argument("--ratio-test", type=float, default=0.75, help="Lowe ratio-test threshold for descriptor matching.")
    parser.add_argument("--ransac-threshold-px", type=float, default=1.0, help="RANSAC inlier threshold for fundamental matrix estimation.")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[7, 11, 19], help="SSD disparity patch sizes.")
    parser.add_argument("--max-disparity", type=int, default=64, help="Maximum absolute disparity searched by SSD.")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively in addition to saving them.")
    parser.add_argument("--no-save-plots", action="store_true", help="Skip writing plot PNG files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.show_plots:
        import matplotlib

        matplotlib.use("Agg")

    from mv_reconstruction.config import PipelineConfig
    from mv_reconstruction.pipeline import run_pipeline

    config = PipelineConfig(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        max_features=args.max_features,
        ratio_test=args.ratio_test,
        ransac_threshold_px=args.ransac_threshold_px,
        patch_sizes=tuple(args.patch_sizes),
        max_disparity=args.max_disparity,
        show_plots=args.show_plots,
        save_plots=not args.no_save_plots,
    )
    summary = run_pipeline(config)

    print("Pipeline complete.")
    print(f"Feature counts: {summary.feature_counts}")
    print(f"Raw matches: {summary.raw_matches}")
    print(f"Inlier matches: {summary.inlier_matches}")
    print(f"Triangulated points: {summary.triangulated_points}")
    print(f"Image 2 resection inliers: {summary.resection_inliers}")
    print(f"Rectified: {summary.rectified}")
    print(f"Outputs written: {len(summary.outputs)}")
    print(f"Summary: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

