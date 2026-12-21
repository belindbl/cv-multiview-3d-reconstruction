from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the multi-view stereo reconstruction pipeline.")
    parser.add_argument("--image-dir", type=Path, default=Path("figures"), help="Directory containing 001.jpg, 002.jpg, and 003.jpg.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory where figures and summary.json are written.")
    parser.add_argument("--max-features", type=int, default=8000, help="Maximum SIFT features per image.")
    parser.add_argument("--ratio-test", type=float, default=0.75, help="Lowe ratio-test threshold for descriptor matching.")
    parser.add_argument("--mutual-matching", action="store_true", help="Require mutual (cross-checked) SIFT ratio-test matches.")
    parser.add_argument("--ransac-threshold-px", type=float, default=1.0, help="RANSAC inlier threshold for fundamental matrix estimation.")
    parser.add_argument(
        "--stereo-method",
        choices=("zncc", "sgbm", "ssd"),
        default="zncc",
        help="Dense stereo matching algorithm for the patch-size sweep (default: zncc).",
    )
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[7, 11, 19], help="Stereo disparity patch sizes.")
    parser.add_argument("--max-disparity", type=int, default=64, help="Maximum half-span disparity searched by stereo matching.")
    parser.add_argument("--no-auto-disparity-range", action="store_true", help="Disable sparse-inlier guided disparity range estimation.")
    parser.add_argument("--lrc-threshold-px", type=float, default=1.5, help="Left-right consistency threshold in pixels (0 disables LRC).")
    parser.add_argument("--no-subpixel", action="store_true", help="Disable parabolic subpixel disparity refinement.")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively in addition to saving them.")
    parser.add_argument("--view-3d", action="store_true", help="Open an interactive PyVista 3D window for the sparse reconstruction.")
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
        mutual_matching=args.mutual_matching,
        ransac_threshold_px=args.ransac_threshold_px,
        stereo_method=args.stereo_method,
        patch_sizes=tuple(args.patch_sizes),
        max_disparity=args.max_disparity,
        auto_disparity_range=not args.no_auto_disparity_range,
        lrc_threshold_px=args.lrc_threshold_px,
        subpixel_refinement=not args.no_subpixel,
        show_plots=args.show_plots,
        view_3d=args.view_3d,
        save_plots=not args.no_save_plots,
    )
    summary = run_pipeline(config)

    ref_patch = 11 if 11 in summary.disparity_stats else config.patch_sizes[0]
    ref_stats = summary.disparity_stats[ref_patch]

    print("Pipeline complete.")
    print(f"Feature counts: {summary.feature_counts}")
    print(f"Raw matches: {summary.raw_matches}")
    print(f"Inlier matches: {summary.inlier_matches}")
    print(f"Triangulated points: {summary.triangulated_points}")
    print(f"Image 2 resection inliers: {summary.resection_inliers} (mean err: {summary.resection_error_mean:.2f} px)")
    print(
        f"Rectified: {summary.rectified} "
        f"(median epipolar dy: {summary.rectification_metrics['vertical_error_median_px']:.2f} px)"
    )
    print(f"Disparity range: {summary.disparity_range}")
    print(
        f"{summary.stereo_method.upper()} {ref_patch}x{ref_patch}: "
        f"med err={ref_stats['sparse_median_ae_px']:.2f} px, "
        f"<2px={ref_stats['sparse_within_2px']:.1%}, "
        f"valid={ref_stats['valid_fraction']:.1%}"
    )
    print(
        f"SGBM ({config.sgbm_block_size}x{config.sgbm_block_size}): "
        f"med err={summary.sgbm_stats['sparse_median_ae_px']:.2f} px, "
        f"<2px={summary.sgbm_stats['sparse_within_2px']:.1%}, "
        f"valid={summary.sgbm_stats['valid_fraction']:.1%}"
    )
    print(f"Outputs written: {len(summary.outputs)}")
    print(f"Summary: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
