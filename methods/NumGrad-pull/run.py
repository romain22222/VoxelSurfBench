from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh


THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

from command_runner import run_command
from python_env import python_executable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NumGrad-Pull with optional visibility normals.")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True, help="Point cloud (.ply or .xyz, first 3 columns = xyz).")
    parser.add_argument("--visnormals", type=Path, help="Voxel-derived visibility normals (x y z nx ny nz) used for normal loss supervision.")
    parser.add_argument("--grid-dim", type=int, help="Voxel grid size; required with --visnormals.")
    parser.add_argument("--shape-name", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-mesh", type=Path, required=True)
    parser.add_argument("--maxiter", type=int, help="Override train.maxiter (default 50000 from ngpull.conf).")
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def load_points(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".ply":
        cloud = trimesh.load(path, process=False)
        points = np.asarray(cloud.vertices, dtype=np.float64)
    else:
        raw = np.loadtxt(path, dtype=np.float64)
        points = raw.reshape(1, -1)[:, :3] if raw.ndim == 1 else raw[:, :3]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f"Invalid point cloud: {path}")
    return points


def prepare_visibility_normals(source: Path, destination: Path, grid_dim: int) -> None:
    """Convert DGtal visibility normals into the frame expected by NPN/NumGrad-Pull data loaders."""
    raw = np.loadtxt(source, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if not np.isfinite(raw).all():
        raise ValueError(f"Visibility normals contain non-finite values: {source}")

    if raw.shape[1] >= 6:
        positions = raw[:, :3][:, [2, 1, 0]]
        positions = (positions - 0.5) / float(grid_dim) - 0.5
        normals = raw[:, 3:6][:, [2, 1, 0]]
        converted = np.column_stack((positions, normals))
    elif raw.shape[1] == 3:
        converted = raw[:, [2, 1, 0]]
    else:
        raise ValueError(f"Expected visibility normals with 3 or 6 columns, got {raw.shape}: {source}")

    np.savetxt(destination, converted, fmt="%.9g")


def write_input_ply(points: np.ndarray, destination: Path) -> tuple[np.ndarray, float]:
    """Write the cloud as PLY and return the (center, scale) NumGrad-Pull will apply.

    NumGrad-Pull's process_data() recentres on the bbox centre and divides by the
    largest bbox extent; we compute the same values to map the mesh back afterwards.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2.0
    scale = float((hi - lo).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate point cloud extent.")
    trimesh.PointCloud(points).export(destination)
    return center, scale


def restore_mesh_frame(mesh_path: Path, center: np.ndarray, scale: float) -> None:
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"NumGrad-Pull output is not a non-empty triangle mesh: {mesh_path}")
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale + center
    mesh.export(mesh_path)


def create_config(
    template: Path,
    destination: Path,
    data_dir: Path,
    output_root: Path,
    maxiter: int | None,
) -> None:
    replacements = {
        "data_dir": data_dir.resolve().as_posix().rstrip("/") + "/",
        "base_exp_dir": output_root.resolve().as_posix().rstrip("/") + "/",
    }
    found = set()
    lines: list[str] = []
    for line in template.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(\s*)(data_dir|base_exp_dir)\s*=.*$", line)
        if match:
            key = match.group(2)
            lines.append(f'{match.group(1)}{key} = "{replacements[key]}"')
            found.add(key)
            continue
        if maxiter is not None:
            match = re.match(r"^(\s*)maxiter\s*=.*$", line)
            if match:
                lines.append(f"{match.group(1)}maxiter = {maxiter}")
                found.add("maxiter")
                continue
        lines.append(line)
    required = set(replacements)
    if maxiter is not None:
        required.add("maxiter")
    missing = required - found
    if missing:
        raise ValueError(f"NumGrad-Pull config is missing settings: {', '.join(sorted(missing))}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    points_path = args.points.resolve()
    visnormals = args.visnormals.resolve() if args.visnormals else None
    work_dir = args.work_dir.resolve()
    output_mesh = args.output_mesh.resolve()
    python = python_executable()

    if not (repo_dir / "run.py").is_file():
        raise FileNotFoundError(f"NumGrad-Pull repository not found: {repo_dir}. Run methods/NumGrad-pull/build.py first.")
    if not python.is_file():
        raise FileNotFoundError(f"Shared Python environment not found: {python}. Run methods/NumGrad-pull/build.py first.")
    if not points_path.is_file():
        raise FileNotFoundError(f"NumGrad-Pull point cloud not found: {points_path}")
    if visnormals is not None and not visnormals.is_file():
        raise FileNotFoundError(f"NumGrad-Pull visibility normals not found: {visnormals}")
    if visnormals is not None and (args.grid_dim is None or args.grid_dim < 1):
        raise ValueError("--grid-dim must be positive when --visnormals is supplied.")

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # A stale .npz would be reused by DatasetNP and skip preprocessing.
    stale = data_dir / f"{args.shape_name}.npz"
    if stale.exists():
        stale.unlink()
    cloud = load_points(points_path)
    center, scale = write_input_ply(cloud, data_dir / f"{args.shape_name}.ply")
    visnormals_data = data_dir / f"{args.shape_name}_visnormals.xyz"
    if visnormals is not None:
        prepare_visibility_normals(visnormals, visnormals_data, int(args.grid_dim))
    elif visnormals_data.exists():
        visnormals_data.unlink()

    run_name = "reconstruction"
    output_root = work_dir / "outs"
    run_output = output_root / run_name / "outputs"
    if run_output.exists():
        shutil.rmtree(run_output)
    config = work_dir / f"{args.shape_name}_ngpull.conf"
    create_config(
        repo_dir / "confs" / "ngpull.conf",
        config,
        data_dir,
        output_root,
        args.maxiter,
    )

    check_cuda = (
        "import torch\n"
        "if not torch.cuda.is_available():\n"
        "    raise SystemExit('NumGrad-Pull requires a CUDA-capable GPU and CUDA-enabled PyTorch.')"
    )
    run_command(python, ["-c", check_cuda])
    run_command(python, [
        repo_dir / "run.py",
        "--gpu", str(args.gpu),
        "--conf", str(config),
        "--dataname", args.shape_name,
        "--dir", run_name,
    ], cwd=repo_dir)

    candidates = sorted(run_output.glob("*.ply"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"NumGrad-Pull did not produce a mesh in {run_output}")
    output_mesh.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidates[-1], output_mesh)
    restore_mesh_frame(output_mesh, center, scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
