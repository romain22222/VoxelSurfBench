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
| `run_shape.py --shape-dir S [--methods a,b] [--recurse N]` | all methods on one shape or shapes at a selected depth under a root |
| `run_shape.py --shape-dir S --recenter-only` | recompute volume-based recentering/metrics from existing `base.*` meshes |
| `run_method.py --method M [--shapes-root R]` | one method on all shapes |
| `run_method.py --method M --shapes-root R --recenter-only` | recenter existing outputs for one method across shapes |
| `adjust_camera.py --shape-dir S` | Polyscope with GT + `.vol`; "Save camera" writes `gt/camera.json` (view, ground plane, colors, materials...) |
| `visualize_overlays.py --shape-dir S` | Polyscope overlay (GT only at startup; use `--show-all` or `--show-points`; `--raw` selects `base.<ext>`) |
| `recompute_metrics.py --measure all` | recalculate selected C++ metrics on existing successful runs |

Common options of the runners: `--overwrite`, `--recenter-only`, `--stop-on-error`, `--dry-run`, `--python`,
`--surface-samples`, `--simplify-face-ratio` (optional mesh decimation before alignment and metrics; for example, `0.1`
targets 10% of the faces). Decimation is disabled by default; `pymeshlab` is required when it is enabled.
For `run_shape.py`, `--recurse 0` (default) treats `S` as one shape, `--recurse 1` selects its direct child shapes,
`--recurse 2` selects shapes two directory levels below it, and `--recurse -1` searches all depths. The depth is exact
except for `-1`; use `--dry-run` to preview the selected shapes and resolved method commands.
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

`dataPreparation/prepare_shape.py` generates the normalized GT, voxel volume, BINVOX input, surface point cloud and
visibility normals from a source triangle mesh. Build the bundled visibility tool once with
`python dataPreparation/visibilityLattices/build.py`; on Windows it uses WSL2 (DGtal, Polyscope and OpenMP must be
available there).

```
python dataPreparation/prepare_shape.py --mesh path/to/source_mesh.obj \
    --shape-dir path/to/experiment/shape --resolution 64
```

See the [data preparation guide](dataPreparation/README.md) for rotations, morphology and output details.

## End-to-end workflow and method integration

For the staged end-to-end workflow, including preparing a shape, running methods and adding/testing a method, see the
[examples guide](examples/README.md).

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
