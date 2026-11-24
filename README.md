# VoxelSurfBench

[Article — coming soon](#article)

Benchmark of surface reconstruction methods from voxel data.

```
pip install -r requirements.txt
```

## Layout of a shape

```
experiments/
  shapes/<shape>/
    gt/                 inputs + ground truth
    <method>/           one folder per method
  shapes_128/<shape>/   same layout
  shapes_rot/<shape>/   same layout
```

`gt/` contains `shape.vol`, `shape.binvox`, `visnormals.xyz`, `source.json`, the point cloud `<shape>.ply` sampled
from the exposed voxel faces of `shape.vol`, `gt.<ext>` and (after camera setup) `camera.json`.
`base.<ext>` is the raw method output; `aligned.<ext>` is mapped to the input-volume frame and recentered against the
exposed surface of `shape.vol` (without fitting to `gt.ply`). The correction is a bounded, translation-only symmetric
surface-Chamfer fit (±4 voxels); its vector and fit distances are recorded in `results.json`, which also stores metrics
in voxel units and run information.

## Scripts

| Script | Purpose |
|---|---|
| `add_method.py` | register a method in `methods.json` (command line, or interactive when run without parameters / with `-i`) |
| `run_shape.py --shape-dir S [--methods a,b]` | all methods on one shape |
| `run_shape.py --shape-dir S --recenter-only` | recompute volume-based recentering/metrics from existing `base.*` meshes |
| `run_method.py --method M [--shapes-root R]` | one method on all shapes |
| `run_method.py --method M --shapes-root R --recenter-only` | recenter existing outputs for one method across shapes |
| `adjust_camera.py --shape-dir S` | Polyscope with GT + `.vol`; "Save camera" writes `gt/camera.json` (view, ground plane, colors, materials...) |
| `visualize_overlays.py --shape-dir S` | Polyscope overlay (GT only at startup; use `--show-all` or `--show-points`; `--raw` selects `base.<ext>`) |
| `recompute_metrics.py --measure all` | recalculate selected C++ metrics on existing successful runs |

Common options of the runners: `--overwrite`, `--recenter-only`, `--stop-on-error`, `--dry-run`, `--python`,
`--surface-samples`.
All experiment data belongs below `experiments/`, which is ignored by git. `run_method.py` and
`recompute_metrics.py` search it recursively; use `--shapes-root experiments/shapes_128` to restrict the set.
`methods.json` contains the bundled methods; add more with `add_method.py` before using the runners.

## Bundled reconstruction methods

The registry includes the methods from the Reconstruction and NDC repositories, plus NeuralPull without normals (NP)
and with visibility normals (NPN). NPN is the [NeuralPull-Normals](https://github.com/romain22222/NeuralPull-Normals)
variant of the official [PyTorch NeuralPull implementation](https://github.com/mabaorui/NeuralPull-Pytorch); it adds
an orientation-invariant loss on DGtal visibility normals.
For NPN, the six-column DGtal file is transformed into the point-cloud frame and its position/vector pairs are used
together; the method's temporary point-cloud normalization is also inverted on the output mesh.
Prepare a method before running it:

```
python methods/Reconstruction/build.py
python methods/NDC/build.py
python methods/NPN/build.py
```

Python methods share the project's root `.venv`, created by the first Python build. Reconstruction builds in WSL2 on
Windows. NDC compiles its extension and downloads the pretrained weights; it uses CPU PyTorch by default, or CUDA with
`--torch-backend cuda`. NP and NPN share the same CUDA-enabled build and require a CUDA-capable GPU; NPN additionally
uses DGtal visibility normals, with a default normal-loss weight of `0.1`. The NPN build clones the dedicated
NeuralPull-Normals repository. NumGrad-Pull has a reserved directory under `methods/` for its later integration.
Source checkouts and virtual environments are ignored by Git.

## Preparing a shape

`dataPreparation/prepare_shape.py` builds the benchmark inputs from an original triangle mesh (not an existing
voxelization): it normalizes and voxelizes the mesh, samples the point cloud from the resulting `.vol` surface (not
from the GT mesh), creates the `.binvox` input and computes DGtal visibility normals. Build the bundled tool once with
`python dataPreparation/visibilityLattices/build.py`; on Windows the build and execution use WSL2. Its C++ dependencies
(DGtal, Polyscope and OpenMP) must be installed in WSL.

```
python dataPreparation/prepare_shape.py \
    --mesh path/to/gt \
    --shape-dir path/to/experiment/base \
    --resolution 64
```

Replace `path/to/gt` with the source mesh path and `path/to/experiment/base` with the output shape directory. By default,
the output directory is `experiments/shapes/<shapeName>`. See the [data preparation README](dataPreparation/README.md) for
details and more options.

Pass `--rotation X Y Z` for extrinsic XYZ Euler angles in degrees, or `--random-rotation` to sample each angle from an
equal mixture of Gaussians centered at 25° and 65° (σ = 5°; 3σ reaches 10°–40° or 50°–80°). The distribution is not
truncated, so angles outside those ranges remain possible but unlikely. Random rotations are reproducible with
`--seed`. Rotation is applied before voxelization; the rotated bounds are normalized to fit the target cube, and the
applied angles and distribution are recorded in the manifest.

The resulting `gt/` folder contains the normalized reference mesh, voxel-surface point cloud, 64³ volume and BINVOX
inputs, visibility normals, the original source mesh and a preparation manifest.

## Registering a method

A method is any command that reads the inputs of `gt/` and writes a mesh to `$OUTPUT_MESH` (`base.<ext>`).
Its raw output is converted to the GT frame from the `alignment` entry (`frame`, `swap_xz`, `scale_divisor`,
`offset_voxels`, `offset_voxels_by_grid`), following DGNS's deterministic `raw_to_gt_frame` postprocess; no
per-shape fitting to the GT is applied. See `alignment.py`; available placeholders are listed in `pipeline.py`.
`methods/command_runner.py` centralizes OS-aware command execution; pass an executable and argument list instead of
assembling a shell command string (the Reconstruction adapter uses a quoted Bash script only for WSL).

```
python add_method.py --name mc --path '$ROOT/adapters/run_mc.py' --args '--vol $VOL --output $OUTPUT_MESH' \
    --output-ext obj --swap-xz --offset-voxels 1.0
```

## Supporting a new 3D format

Add `3dObjectHandlers/<format>.py` with a subclass of `Object3D` (template: `3dObjectHandlers/3dObject.py`)
implementing `load`, `save` and `register_polyscope`. It is discovered automatically.
Mesh handlers currently cover OBJ, OFF and PLY; the VOL handler reads, writes and visualizes voxel grids.

## Metrics

Every benchmark metric is computed by a C++ executable under `metrics/`: `objCompare.cpp` handles sampled surface
distances and normal angles, `objTopology.cpp` topology and area/volume, and `objBbox.cpp` bounding-box measures.
Python only handles mesh I/O, invokes the executables and stores their JSON results. To build:

```
cmake -S metrics -B metrics/build
cmake --build metrics/build --config Release
```

The recompute command accepts the same selection and execution controls as the original project: `--measure`
(`all`, `trim90`, `normal_angles`, `new`, or a metric key), `--shapes-root`, `--methods`, `--exclude-methods`,
`--surface-samples`, `--workers`, `--since`, and `--dry-run`.

## Article

The paper is not yet published. A public article link will be added here when it is available.
