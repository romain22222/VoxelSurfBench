from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.command_runner import run_command

VISIBILITY_RUNNER = ROOT / "dataPreparation" / "visibilityLattices" / "run.py"


def _write_binvox(grid: np.ndarray, path: Path) -> None:
    dimensions = grid.shape
    flattened = np.transpose(grid > 0, (0, 2, 1)).astype(np.uint8).ravel()
    encoded = bytearray()
    value = int(flattened[0])
    count = 0
    for item in flattened:
        item = int(item)
        if item == value and count < 255:
            count += 1
            continue
        encoded.extend((value, count))
        value = item
        count = 1
    encoded.extend((value, count))

    header = (
        f"#binvox 1\n"
        f"dim {dimensions[0]} {dimensions[1]} {dimensions[2]}\n"
        "translate -0.5 -0.5 -0.5\n"
        "scale 1\n"
        "data\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.encode("ascii") + encoded)


def _run_visibility_normals(
    volume_path: Path,
    normals_path: Path,
    gridstep: float,
    radius: int,
) -> None:
    run_command(
        sys.executable,
        [
            VISIBILITY_RUNNER,
            "--vol",
            volume_path.resolve(),
            "--output",
            normals_path.resolve(),
            "--gridstep",
            str(gridstep),
            "--radius",
            str(radius),
        ],
    )

    if not normals_path.is_file() or normals_path.stat().st_size == 0:
        raise FileNotFoundError(f"visibilityLattices did not produce visibility normals: {normals_path}")
    normals = np.loadtxt(normals_path)
    if normals.ndim != 2 or normals.shape[1] not in (3, 6) or not np.isfinite(normals).all():
        raise ValueError(f"Invalid visibility-normal data in {normals_path}: {normals.shape}")


def _normalize_mesh(
    mesh_path: Path,
    rotation_matrix: np.ndarray,
) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Expected a triangle mesh with vertices and faces: {mesh_path}")

    mesh.apply_transform(rotation_matrix)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center = bounds.mean(axis=0)
    scale = float(np.ptp(bounds, axis=0).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Cannot normalize a mesh with degenerate bounds: {mesh_path}")
    mesh.apply_translation(-center)
    mesh.apply_scale(1.0 / scale)
    return mesh, center, scale


def _apply_morphology(grid: np.ndarray, operation: str, iterations: int) -> np.ndarray:
    if operation == "none":
        return grid.copy()

    reducer = np.maximum if operation == "dilation" else np.minimum
    result = grid.copy()
    for _ in range(iterations):
        updated = result.copy()
        for axis in range(3):
            for direction in (-1, 1):
                source = [slice(None)] * 3
                target = [slice(None)] * 3
                if direction < 0:
                    source[axis] = slice(None, -1)
                    target[axis] = slice(1, None)
                else:
                    source[axis] = slice(1, None)
                    target[axis] = slice(None, -1)
                updated[tuple(target)] = reducer(updated[tuple(target)], result[tuple(source)])
        result = updated
    return result


def _sample_random_euler_xyz(rng: np.random.Generator) -> np.ndarray:
    intervals = np.array([[10.0, 40.0], [50.0, 80.0]])
    interval_indices = rng.integers(0, len(intervals), size=3)
    angles = np.empty(3, dtype=np.float64)
    for axis, interval_index in enumerate(interval_indices):
        lower, upper = intervals[interval_index]
        mean = (lower + upper) / 2
        sigma = (upper - lower) / 6
        angles[axis] = rng.normal(mean, sigma)
    return angles


def _rotation_matrix(args: argparse.Namespace) -> tuple[np.ndarray, dict[str, object]]:
    if args.rotation is not None:
        angles = np.deg2rad(args.rotation)
        matrix = trimesh.transformations.euler_matrix(*angles, axes="sxyz")
        rotation = {
            "mode": "specified",
            "euler_xyz_degrees": args.rotation,
        }
    elif args.random_rotation:
        rng = np.random.default_rng(args.seed)
        euler_xyz = _sample_random_euler_xyz(rng)
        matrix = trimesh.transformations.euler_matrix(*np.deg2rad(euler_xyz), axes="sxyz")
        rotation = {
            "mode": "random_gaussian_euler_xyz",
            "seed": args.seed,
            "euler_xyz_degrees": euler_xyz.tolist(),
            "distribution": {
                "intervals_degrees": [[10, 40], [50, 80]],
                "component_means_degrees": [25, 65],
                "sigma_degrees": 5,
                "truncated": False,
            },
        }
    else:
        matrix = np.eye(4)
        rotation = {"mode": "none"}

    rotation["matrix"] = matrix[:3, :3].tolist()
    return matrix, rotation


def _prepare_single_shape(args: argparse.Namespace) -> Path:
    mesh_path = args.mesh.resolve()
    shape_dir = args.shape_dir.resolve()
    gt_dir = shape_dir / "gt"
    shape_name = shape_dir.name
    outputs = (
        gt_dir / "source.stl",
        gt_dir / "gt.ply",
        gt_dir / f"{shape_name}.ply",
        gt_dir / "shape.vol",
        gt_dir / "shape.binvox",
        gt_dir / "visnormals.xyz",
        gt_dir / "source.json",
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Preparation outputs already exist; pass --overwrite to replace them:\n"
            + "\n".join(str(path) for path in existing)
        )

    rotation_matrix, rotation = _rotation_matrix(args)
    mesh, center, scale = _normalize_mesh(mesh_path, rotation_matrix)
    gt_dir.mkdir(parents=True, exist_ok=True)
    source_path = gt_dir / "source.stl"
    if mesh_path != source_path:
        source_path.write_bytes(mesh_path.read_bytes())
    mesh.export(gt_dir / "gt.ply")

    voxelized = mesh.voxelized(pitch=1.0 / args.resolution).fill()
    voxel_centers = np.asarray(voxelized.points)
    indices = np.floor((voxel_centers + 0.5) * args.resolution).astype(np.int64)
    inside = np.all((indices >= 0) & (indices < args.resolution), axis=1)
    grid = np.zeros((args.resolution,) * 3, dtype=np.uint8)
    grid[tuple(indices[inside].T)] = 255
    if not grid.any():
        raise ValueError("Voxelization is empty; check the input mesh and resolution.")
    occupied_before_morphology = int(np.count_nonzero(grid))
    grid = _apply_morphology(grid, args.morphology, args.morphology_iterations)
    if not grid.any():
        raise ValueError("Morphology removed every occupied voxel; reduce the erosion iterations.")

    vol_handler = importlib.import_module("3dObjectHandlers.vol")
    from common import get_handler, load_grid_from_vol, voxel_quads

    volume_path = gt_dir / "shape.vol"
    get_handler(".vol").save(vol_handler.VolGrid(grid), volume_path)
    _write_binvox(grid, gt_dir / "shape.binvox")
    voxel_vertices, voxel_quads_faces = voxel_quads(load_grid_from_vol(volume_path))
    voxel_faces = np.concatenate(
        (voxel_quads_faces[:, [0, 1, 2]], voxel_quads_faces[:, [0, 2, 3]]),
        axis=0,
    )
    voxel_surface = trimesh.Trimesh(vertices=voxel_vertices, faces=voxel_faces, process=False)
    points, _ = trimesh.sample.sample_surface(voxel_surface, args.point_count, seed=args.seed)
    trimesh.PointCloud(vertices=points).export(gt_dir / f"{shape_name}.ply")
    _run_visibility_normals(
        volume_path,
        gt_dir / "visnormals.xyz",
        args.gridstep,
        args.radius,
    )

    manifest = {
        "source_mesh": source_path.name,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "resolution": args.resolution,
        "normalization": {
            "center": center.tolist(),
            "scale": scale,
            "target_bounds": [-0.5, 0.5],
        },
        "rotation": rotation,
        "point_sampling": {
            "source": "shape.vol",
            "method": "uniform area sampling over exposed voxel faces",
            "count": args.point_count,
            "seed": args.seed,
        },
        "voxelization": {
            "method": "trimesh.voxelized(pitch=1/resolution).fill()",
            "occupied_voxels_before_morphology": occupied_before_morphology,
            "occupied_voxels": int(np.count_nonzero(grid)),
        },
        "morphology": {
            "operation": args.morphology,
            "iterations": args.morphology_iterations,
            "connectivity": "6-neighbor axis-aligned cross; outside-domain neighbors are ignored",
        },
        "visibility_normals": {
            "method": "DGtal visibilityLattices",
            "gridstep": args.gridstep,
            "radius": args.radius,
        },
    }
    (gt_dir / "source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return shape_dir


def prepare_shape(args: argparse.Namespace) -> list[Path]:
    if args.random_rotation_count == 0:
        return [_prepare_single_shape(args)]

    if args.rotation is not None or args.random_rotation:
        raise ValueError("--random-rotation-count cannot be combined with --rotation or --random-rotation.")

    shape_dirs = []
    for shape_id in range(1, args.random_rotation_count + 1):
        variant_args = argparse.Namespace(**vars(args))
        variant_args.shape_dir = args.shape_dir.with_name(f"{args.shape_dir.name}_{shape_id}")
        variant_args.random_rotation = True
        variant_args.seed = args.seed + shape_id - 1
        shape_dirs.append(_prepare_single_shape(variant_args))
    return shape_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create VoxelSurfBench inputs from an original triangle mesh."
    )
    parser.add_argument("--mesh", type=Path, required=True, help="Original source mesh; existing voxels are not used.")
    parser.add_argument("--shape-dir", type=Path, required=True, help="Output shape directory containing gt/.")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--point-count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--random-rotation-count",
        type=int,
        default=0,
        help="Generate this many randomly rotated shapes in <shape-dir>_<id> folders (0 disables batch generation).",
    )
    rotation_group = parser.add_mutually_exclusive_group()
    rotation_group.add_argument(
        "--rotation",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Apply extrinsic XYZ Euler angles in degrees before normalization and voxelization.",
    )
    rotation_group.add_argument(
        "--random-rotation",
        action="store_true",
        help="Sample XYZ angles from Gaussian peaks at 25/65 degrees; --seed makes it reproducible.",
    )
    parser.add_argument("--gridstep", type=float, default=1.0)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument(
        "--morphology",
        choices=("none", "dilation", "erosion"),
        default="none",
        help="Apply a 6-neighbor voxel dilation or erosion before writing the benchmark inputs.",
    )
    parser.add_argument("--morphology-iterations", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.resolution < 2:
        parser.error("--resolution must be at least 2.")
    if args.point_count < 1:
        parser.error("--point-count must be positive.")
    if args.random_rotation_count < 0:
        parser.error("--random-rotation-count cannot be negative.")
    if args.gridstep <= 0:
        parser.error("--gridstep must be positive.")
    if args.radius < 1:
        parser.error("--radius must be positive.")
    if args.morphology_iterations < 1:
        parser.error("--morphology-iterations must be positive.")
    if args.rotation is not None and not np.isfinite(args.rotation).all():
        parser.error("--rotation angles must be finite.")
    return args


if __name__ == "__main__":
    for shape_dir in prepare_shape(parse_args()):
        print(shape_dir)
