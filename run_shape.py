"""Run the pipeline for every method (or a subset) on one or more shapes.

    python run_shape.py --shape-dir experiments/shapes/barrel_stove
    python run_shape.py --shape-dir experiments/shapes/barrel_stove --methods mc,dc --overwrite
    python run_shape.py --shape-dir experiments/shapes/barrel_stove --recenter-only
    python run_shape.py --shape-dir experiments/shapes --recurse 1
    python run_shape.py --shape-dir experiments --recurse 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import METHODS_FILE, list_shape_dirs, load_registry
from pipeline import recenter_existing_method, run_if_needed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape-dir", type=Path, required=True, help="Shape folder, or a root containing shapes when --recurse is used.")
    parser.add_argument(
        "--recurse",
        type=int,
        default=0,
        help="Shape depth below --shape-dir: 0=itself (default), 1=direct children, 2=grandchildren; -1=all depths.",
    )
    parser.add_argument("--methods", type=str, default="all", help="Comma-separated list or 'all'.")
    parser.add_argument("--methods-file", type=Path, default=METHODS_FILE)
    parser.add_argument("--python", type=str, default=None, help="Python executable forced for Python-based methods.")
    parser.add_argument("--surface-samples", type=int, default=100000)
    parser.add_argument(
        "--simplify-face-ratio",
        type=float,
        default=None,
        help="Optionally decimate the raw output mesh before alignment/metrics (for example 0.1 keeps about 10%% of faces).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run methods even if their results already exist.")
    parser.add_argument(
        "--recenter-only",
        action="store_true",
        help="Recompute volume-based recentering and metrics from existing base meshes.",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve the commands without running them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.recurse < -1:
        raise SystemExit("--recurse must be -1 (all depths) or a non-negative integer.")
    if args.simplify_face_ratio is not None and not 0 < args.simplify_face_ratio <= 1:
        raise SystemExit("--simplify-face-ratio must be in (0, 1].")
    if args.recenter_only and (args.overwrite or args.dry_run):
        raise SystemExit("--recenter-only cannot be combined with --overwrite or --dry-run.")
    registry = load_registry(args.methods_file)
    if args.methods.strip().lower() == "all":
        methods = list(registry)
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in methods if m not in registry]
        if unknown:
            raise SystemExit(f"Unknown method(s): {', '.join(unknown)}")
    if not methods:
        raise SystemExit(f"No method registered in {args.methods_file} (see add_method.py).")

    shapes_root = args.shape_dir.resolve()
    if args.recurse == 0:
        shape_dirs = [shapes_root] if (shapes_root / "gt").is_dir() else []
    else:
        discovered = list_shape_dirs(shapes_root)
        shape_dirs = [
            path for path in discovered
            if args.recurse == -1 or len(path.relative_to(shapes_root).parts) == args.recurse
        ]
    if not shape_dirs:
        depth = "all depths" if args.recurse == -1 else f"depth {args.recurse}"
        raise SystemExit(f"No shape folder (with a 'gt' folder) found under {shapes_root} at {depth}.")

    statuses: dict[str, str] = {}
    stop = False
    for shape_dir in shape_dirs:
        relative_shape = shape_dir.relative_to(shapes_root)
        shape_label = relative_shape.as_posix() if relative_shape != Path(".") else shape_dir.name
        for method in methods:
            key = f"{shape_label} / {method}"
            print(f"[run] {key}")
            if args.recenter_only:
                try:
                    recenter_existing_method(
                        shape_dir,
                        method,
                        methods_file=args.methods_file,
                        surface_samples=args.surface_samples,
                        simplify_face_ratio=args.simplify_face_ratio,
                    )
                    statuses[key] = "success"
                except Exception as exc:
                    print(f"[error] {key}: {exc}")
                    statuses[key] = "failed"
            else:
                statuses[key] = run_if_needed(
                    shape_dir,
                    method,
                    methods_file=args.methods_file,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                    surface_samples=args.surface_samples,
                    python_executable=args.python,
                    simplify_face_ratio=args.simplify_face_ratio,
                )
            print(f"[{statuses[key]}] {key}")
            if statuses[key] == "failed" and args.stop_on_error:
                stop = True
                break
        if stop:
            break

    print("\n" + "\n".join(f"{name:50s} {status}" for name, status in statuses.items()))
    return 1 if "failed" in statuses.values() else 0


if __name__ == "__main__":
    sys.exit(main())
