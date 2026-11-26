# Data preparation

`prepare_shape.py` follows the DGNS data-preparation path for visibility-supervised NeuralPull, but starts from the
original triangle mesh rather than a precomputed voxelization. It normalizes and voxelizes the mesh at an exact cubic
resolution, writes the benchmark's `.vol` and NDC-compatible `.binvox` inputs, then samples the point cloud uniformly
over the exposed voxel faces read back from the `.vol`. It currently invokes the bundled DGtal `visibilityLattices`
adapter to produce the visibility normals. This path is temporary: it will be replaced by a script that invokes the
DGtal shortcut directly; the migration PR is in progress. An optional rotation can be applied to the source mesh before
normalization and voxelization; the rotated bounds are normalized to fit the target cube, so the shape is not clipped.
The point cloud is therefore derived from the voxelization, not sampled from the GT mesh.

Build the bundled visibility tool once with `python dataPreparation/visibilityLattices/build.py`. On Windows, building
and execution use WSL2. Install the upstream C++ prerequisites (DGtal, Polyscope and OpenMP) in that WSL distribution.
The build clones the upstream repository into `dataPreparation/visibilityLattices/visibilityLattices` and applies a
temporary compatibility patch for headless `--saveNormals` export; it can be removed once the upstream PR is released.

```
python dataPreparation/prepare_shape.py \
    --mesh path/to/gt \
    --shape-dir path/to/experiment/base \
    --resolution 64 \
    --rotation 20 35 10
```

Replace `path/to/gt` with the source mesh path and `path/to/experiment/base` with the output shape directory. By default,
the output directory is `experiments/shapes/<shapeName>`.

The output includes `gt/gt.ply`, `gt/octaflower.ply` (points sampled from the `.vol` surface), `gt/shape.vol`,
`gt/shape.binvox`, `gt/visnormals.xyz`, `gt/source.stl`, and a `gt/source.json` manifest. The point count, random seed,
visibility grid step and radius can be overridden. Use `--rotation X Y Z` for extrinsic XYZ Euler angles in degrees,
or `--random-rotation` for independent XYZ angles sampled from an equal mixture of Gaussians centered at
25° and 65°. Each component has σ = 5°, so 3σ reaches 10°–40° or 50°–80°; the distribution is not truncated, and
angles outside those ranges remain possible but unlikely. The random result is reproducible with `--seed`. The applied
angles and distribution are recorded in the manifest. Use `--overwrite` only when intentionally regenerating existing
inputs.

Optionally apply a 6-neighbor voxel operation to the filled grid before writing the `.vol`/`.binvox` files and deriving
the point cloud and visibility normals:

```
python dataPreparation/prepare_shape.py --mesh path/to/source.stl --shape-dir experiments/shapes/example \
    --resolution 64 --morphology dilation --morphology-iterations 1
```

`--morphology` accepts `none` (default), `dilation` or `erosion`; each iteration takes the maximum/minimum over the
voxel itself and its in-domain axis-aligned neighbors. Out-of-domain neighbors are ignored, as in the DGtal-style C++
snippet. The number of passes defaults to one. The chosen operation and before/after occupied voxel counts are recorded
in `gt/source.json`; erosion that removes the entire volume is rejected.

To generate several randomly rotated variants in one run, use `--random-rotation-count N`. The provided `--shape-dir`
is then used as a base: for example, `--shape-dir experiments/shapes/octaflower --random-rotation-count 3` creates
`octaflower_1`, `octaflower_2`, and `octaflower_3` as separate shape directories. Each variant uses a distinct seed,
starting at `--seed` and incrementing by one, so the rotations (and point sampling) are reproducible. This option
cannot be combined with `--rotation` or `--random-rotation`.