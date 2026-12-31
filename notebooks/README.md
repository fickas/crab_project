# Notebook sequence

One flight goes through these notebooks in order. Each notebook is thin: its logic lives in the Python
files at the top of the repository, and the notebook calls them. In every notebook the only cell to edit
is the one that starts `# CONFIG`.

The notebooks are written for Colab. The `# SETUP` cell mounts Drive and clones this repository into
`/content/marsh-crab`. It uses the `notebook-cleanup` branch while that branch exists and `main` once it
has been merged and deleted.

Notebooks that use GDAL call `colab_setup.ensure_gdal()` in that cell, because Colab no longer ships the
GDAL Python package. It installs the package once per runtime: about half a minute from a prebuilt wheel,
or a few minutes if it has to be built.

| Notebook | What it does | Status |
|---|---|---|
| `00_frame_qa` | Scans the raw camera frames for displaced blocks and repairs them, before photogrammetry | planned (the code exists as `frame_repair.py`, not yet in this repository) |
| `01_intake` | Works out what was delivered, checks it, and writes the flight's manifest | written |
| `02_align_pansharpen` | Aligns the multispectral bands to the pan and pansharpens them, block by block | written |
| `03_labeling_package` | Builds the QGIS package: imagery, label files with the class dropdown, projects and a guide. One package for everyone by default | written |
| `04_ground_truth` | Works out the format of each label file that comes back (GeoPackage, shapefile or other), converts them to one form, compares people where two labeled the same ground, and builds the ground truth | written |
| `05_features_patches` | Builds model inputs (Pan, NDVI, NDRE) and training patches, and fixes the train, validation and test blocks | planned |
| `06_experiments` | The tuning lab, run many times: one config in, one saved run out, scored on the validation blocks, with all runs compared side by side | planned |
| `07_freeze_evaluate` | Run once per candidate: names the winning run or ensemble and scores it on the test blocks | planned |
| `08_predict_flight` | Labels the entire flight area with the frozen model | planned |
| `09_resolution_test` | Prepares the step to the 400 ft level | planned |

## The manifest

`01_intake` writes `<flight>_manifest.json` into the flight's working folder on Drive, and every later
notebook reads it. The entries later notebooks rely on are these.

- `decision.status` says where the flight stands. `needs_sharpening` and `misaligned` (with unsharpened
  bands delivered) lead to `02_align_pansharpen`. `ready` leads to `03_labeling_package`.
- `roles` names the file and band numbers that hold the pan, the sharpened bands and the unsharpened bands.
- `outputs.blocks` lists the rasters to label and train on. Each block has `pan`, `sharp_5band`
  (Blue, Green, Red, Red edge, NIR) and `labeling_rgb`, all on one pixel grid. A delivery that arrived
  sharpened is a single block written by `01_intake`. A delivery sharpened here has one block per
  survey block, written by `02_align_pansharpen`.

- `labeling` records the packages built by `03_labeling_package`: each labeler's folder, label file and
  regions, the class codes, and the folder where returned label files are collected.

## Labeling packages

`03_labeling_package` builds what people need to label in QGIS (3.28 or newer). The class list and colors
are read from `marsh_utils.py`, which stays the single definition.

By default (`ASSIGN = "everyone"`) it builds one folder for everybody, `packages/everyone/`, covering the
whole flight, with nobody assigned an area. It holds the imagery once, a project and label file anyone can
use (`labeling.qgs`, `labels_YOURNAME.gpkg`), a project and label file for each person named in `LABELERS`,
and a guide. With `ASSIGN = "regions"` it builds one folder per person, with imagery cut to the regions a
file gives them (polygons with a `labeler` field; any common vector format).

Each label file has two layers people draw in:

- `labels` holds polygons with a class. People label damage and banks wherever they see them; they are not
  asked to cover the marsh or to label undamaged ground. If none of the six classes fits, the class is left
  empty and the person's own name for it goes in `subtype`. Polygons may overlap: the class with the higher
  code wins, as in `marsh_utils.PRIORITY`.
- `covered` holds rough outlines of ground that has been looked over. Whatever nobody labeled inside an
  outline counts as `other`. This is how negatives are made without drawing them one by one. An outline
  gives way to every label, so it can be drawn around someone else's work.

People send back one file, their `labels_<name>.gpkg`.

## Ground truth

`04_ground_truth` reads whatever is in the returned folder and writes two files. `gt_labeled.gpkg` (layer
`ground_truth`; `class_id` 0 to 5, `class_name`, `source`) is the one file training reads. `review.gpkg`
(layer `disputed`) lists the places two people classed differently. Those places are left out of the ground
truth until someone fills in the `decision` column and the notebook is run again. Ground inside a `covered`
outline that nobody labeled is written as `other`, and never raises a disagreement. A polygon with no class
but a `subtype` is placed by `CLASS_ALIASES`; without an entry it is left out and its wording is listed. The
wording always stays with the polygon. Ground nobody labeled has
no polygon, and training ignores it. A file whose class numbers could be read two ways (1 to 6, or 0 to 5)
stops the run until `OVERRIDES` says which.

The manifest entry `ground_truth` records the path, the layer, the area per class, how many disputes are
open, and whose files have not come back.

Because the higher class wins where polygons overlap, an `other` polygon drawn on top of a bank polygon
has no effect. Negatives go on ground no bank polygon covers.

Tests: `python tests/test_ground_truth.py`.

## The synthetic track (`S1_synthetic_labels`)

`S1_synthetic_labels` is not part of the sequence for a real flight. It stands in for the labelers so the
notebooks after `03` can be tested before anyone has labeled anything. It writes one label file per labeler
(a GeoPackage, a zipped shapefile, a GeoJSON file and a KML file), with classes assigned by simple rules on
the imagery. When the package is for everyone, the pretend people imitate the real plan: experts who
draw positives only, some in their own words, and a team member who adds `covered` outlines. None of it is ground truth, and every polygon's note says `synthetic`.

Synthetic files never go where real ones go. The notebook writes a second manifest, named after the flight
plus `_synthetic`, that points at the same imagery but at its own folders:

| | Real labels | Synthetic labels |
|---|---|---|
| Manifest | `<flight>_manifest.json` | `<flight>_synthetic_manifest.json` |
| Returned label files | `labels/packages/returned/` | `labels/synthetic/returned/` |
| Ground truth and review file | `labels/` | `labels/synthetic/` |

To run `04` onward on the synthetic track, set `MANIFEST` in each notebook to the synthetic manifest.
Nothing else changes: each notebook takes its folders from the manifest it is given.

Tests: `python tests/test_synthetic_labels.py` builds a small made-up flight and runs `03`, `S1` and the
`04` steps on it, both ways of working. `tests/check_qgis_package.py` opens a built package in QGIS itself.

## The July 24, 2026 flight (`wel_2026_07_24_100ft`)

The flight covers two blocks, 38.4 and 17.7 acres (56.1 in all). Files in `labeling/`:

- `wel_2026_07_24_100ft_outline.geojson` is the outline of the two blocks, traced from the pan ortho.
- `wel_2026_07_24_100ft_regions.gpkg` says who labels where: four labelers, each with one diagonal strip of
  block 1 and one horizontal band of block 2, sharing 10 m with each neighbor. The sand and mud flats at the
  top of block 2 are left out. `03_labeling_package` reads this file.
- `make_regions_wel_2026_07_24.py` is the script that made the regions from the outline.

On Drive, under `salt_marsh/crab_project/`, the flight's working folder is `pan_files/`. It holds the tiled
copies of the two delivered orthos (`pan_tiled_clip_6491.tif`, `ms_tiled_clip_6491.tif`), the saved
co-registration, and the sharpened blocks made in October. The manifest is written there too.

## Older notebooks

`saltmarsh_pansharpen_pipeline_v2.ipynb` and `salt_marsh_crab_unet_wellfleet_model1_training_v2.ipynb`
at the top of the repository are the notebooks this sequence replaces. They are left as they were.
