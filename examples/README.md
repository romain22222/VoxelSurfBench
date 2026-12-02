# End-to-end guide: prepare, run, extend

Run these commands from the repository root. They assume the Python dependencies, metric executables and method
environments have already been built; see the [main README](../README.md) for setup instructions.

## 1. Prepare one shape

Start with the included VolGallery Octaflower mesh. Shape preparation creates the GT reference and method inputs in a
separate experiment directory:

```powershell
python dataPreparation/prepare_shape.py `
  --mesh examples/volgallery/octaflower.stl `
  --shape-dir experiments/shapes/octaflower `
  --resolution 64
```

The generated inputs are in `experiments/shapes/octaflower/gt/`. Check that this directory exists before proceeding.

## 2. Run a first method

Try a single, fast method first, for example Marching Cubes:

```powershell
python run_shape.py --shape-dir experiments/shapes/octaflower --methods mc
```

Check `experiments/shapes/octaflower/mc/` for the raw `base.*` mesh, processed `aligned.*` mesh, `results.json` and
`method.log`. Add `--overwrite` when intentionally repeating a run.

## 3. Run all registered methods

Once the first result is validated, omit `--methods` to run every method currently listed in `methods.json`:

```powershell
python run_shape.py --shape-dir experiments/shapes/octaflower
```

To select only some methods, pass a comma-separated list such as `--methods mc,dc`. Each method writes its output to
`experiments/shapes/octaflower/<method>/`; `results.json` records metrics and run details.

## 3b. Run methods on a folder of shapes

`run_shape.py --recurse N` treats `--shape-dir` as a root and selects shape folders whose `gt/` directory is exactly
`N` levels below it. A shape folder is recognized by its `gt/` directory. The default `--recurse 0` keeps the single-
shape behavior; `1` selects direct child shapes, `2` selects grandchildren, and `-1` searches all depths. Unless
`--methods` is specified, every registered method is run on every selected shape.

Preview all shapes under `experiments/` first, then launch the runs:

```powershell
python run_shape.py --shape-dir experiments --recurse -1 --dry-run
python run_shape.py --shape-dir experiments --recurse -1
```

For example, `--recurse 2` selects both `experiments/shapes/octaflower/` and nested shape folders such as
`experiments/shapes_rot/octaflower_1/`, while excluding shapes at other depths. Add `--methods mc,dc` to restrict the
methods, or `--stop-on-error` to stop after the first failed run. Existing successful results are skipped by default;
add `--overwrite` to rerun them.

## 4. Add and test a method

An adapter invokes the external method, passes it the required inputs and writes its mesh to `$OUTPUT_MESH`. Replace
`path/to/adapter.py` with the path to your adapter, then register it:

```powershell
python add_method.py --name my_method `
  --path '$ROOT/path/to/adapter.py' `
  --args '--vol $VOL --output $OUTPUT_MESH' `
  --output-ext obj
```

`add_method.py` adds the entry to `methods.json`. Arguments are tokenized like shell arguments; in PowerShell, single
quotes keep `$<placeholder>` literal until the benchmark pipeline substitutes their values. Use `--output-path` or
`--output-glob` if the method writes somewhere other than `$OUTPUT_MESH`.

Test the new method on the prepared shape first:

```powershell
python run_shape.py --shape-dir experiments/shapes/octaflower --methods my_method
```

After the single-shape test succeeds, run it across the prepared shape collection:

```powershell
python run_method.py --method my_method --shapes-root experiments/shapes
```

### `$<placeholder>`

The pipeline substitutes these placeholders before launching each method command:

| Placeholder | Value |
|---|---|
| `$ROOT` | VoxelSurfBench repository root |
| `$SHAPE_DIR`, `$SHAPE_NAME` | Shape directory and shape name |
| `$GT_DIR`, `$GT_MESH` | Directory containing GT inputs and the reference mesh |
| `$VOL`, `$BINVOX`, `$VISNORMS` | Voxel volume, BINVOX input and visibility normals |
| `$SOURCE_JSON`, `$CAMERA_JSON` | Preparation metadata and camera settings |
| `$GRID_DIM` | Voxel grid dimension, for example `64` |
| `$METHOD`, `$METHOD_DIR` | Method name and its result directory |
| `$WORKDIR` | Temporary run directory, removed after execution |
| `$OUTPUT_MESH` | Expected raw output mesh path (`base.<extension>`) |

The pipeline then applies the method's `alignment` configuration, recenters from the voxel volume and computes metrics
against the GT. See [`add_method.py`](../add_method.py), [`pipeline.py`](../pipeline.py) and [`alignment.py`](../alignment.py)
for registration and alignment details.

## Example collections and sources

The collection folders contain meshes that can be used as preparation inputs; generated benchmark inputs and results
belong under the git-ignored `experiments/` directory. The Poly Haven and Thingi10K OBJ files are normalized GT mesh
exports recovered from the neighboring experiment repository's commit `5154a8e6`, not the original downloads. Poly Haven
assets are published as CC0; Thingi10K items have per-model licenses, listed below. VolGallery notes separate copyrights
for some meshes and licenses its volume data under CC BY-NC-ND. Check the upstream terms before reuse or redistribution.

| Collection | Included meshes | Upstream source |
|---|---|---|
| `volgallery/` | Octaflower, Stanford Bunny, Chinese Dragon | [VolGallery](https://github.com/dcoeurjo/VolGallery) |
| `polyhaven/` | `barrel_stove`, `brass_diya_lantern`, `chinese_tea_table`, `cross_pein_hammer`, `food_lychee_01`, `moon_rock_02`, `namaqualand_boulder_04`, `painted_wooden_cabinet`, `quiver_tree_02`, `root_cluster_01`, `round_spectacles`, `standing_picture_frame_01` | [Poly Haven](https://polyhaven.com/) |
| `thingy10k/` | Thingi10K IDs 112532, 1458675, 39646, 409636, 41970, 533694, 579055, 71380, 73866, 76572, 838003, 91657 | [Thingi10K dataset](https://ten-thousand-models.appspot.com/) |

Thingi10K mesh attribution (Thingiverse model ID, author and source license recorded in the experiment manifests):

| Thingi10K file ID | Thingiverse model | Author | License |
|---:|---:|---|---|
| 112532 | [39701](https://www.thingiverse.com/thing:39701) | gedup | Attribution-NonCommercial-ShareAlike |
| 1458675 | [83024](https://www.thingiverse.com/thing:83024) | barspin | Creative Commons Attribution |
| 39646 | [11980](https://www.thingiverse.com/thing:11980) | sconine | Creative Commons Attribution-ShareAlike |
| 409636 | [221521](https://www.thingiverse.com/thing:221521) | dutchmogul | Creative Commons Attribution-ShareAlike |
| 41970 | [12919](https://www.thingiverse.com/thing:12919) | beauturner | Creative Commons Attribution-ShareAlike |
| 533694 | [296260](https://www.thingiverse.com/thing:296260) | Curriculum | Creative Commons Attribution |
| 579055 | [329436](https://www.thingiverse.com/thing:329436) | nervoussystem | Creative Commons Attribution-NonCommercial |
| 71380 | [23437](https://www.thingiverse.com/thing:23437) | Thing-O-Fun | Creative Commons Attribution |
| 73866 | [24442](https://www.thingiverse.com/thing:24442) | txoof | Creative Commons Attribution |
| 76572 | [25431](https://www.thingiverse.com/thing:25431) | MakerBot | Creative Commons Attribution |
| 838003 | [442571](https://www.thingiverse.com/thing:442571) | neobobkrause | Attribution-NonCommercial-ShareAlike |
| 91657 | [31520](https://www.thingiverse.com/thing:31520) | pmoews | Creative Commons Attribution |

