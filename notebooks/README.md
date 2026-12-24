# Notebook sequence

One flight goes through these notebooks in order. Each notebook is thin: its logic lives in the Python
files at the top of the repository, and the notebook calls them. In every notebook the only cell to edit
is the one that starts `# CONFIG`.

The notebooks are written for Colab. The `# SETUP` cell mounts Drive and clones this repository into
`/content/marsh-crab`. It uses the `notebook-cleanup` branch while that branch exists and `main` once it
has been merged and deleted.

| Notebook | What it does | Status |
|---|---|---|
| `00_frame_qa` | Scans the raw camera frames for displaced blocks and repairs them, before photogrammetry | planned (the code exists as `frame_repair.py`, not yet in this repository) |
| `01_intake` | Works out what was delivered, checks it, and writes the flight's manifest | written |
| `02_align_pansharpen` | Aligns the multispectral bands to the pan and pansharpens them, block by block | written |
| `03_labeling_package` | Packages the sharpened rasters and a label layer for the experts to label in QGIS | planned |
| `04_ground_truth` | Brings the experts' labels back and builds the ground truth | planned |
| `05_features_patches` | Builds model inputs (Pan, NDVI, NDRE) and training patches | planned |
| `06_train_model1` | Trains the 100 ft model, or an ensemble | planned |
| `07_evaluate` | Measures how well the model predicts at 100 ft | planned |
| `08_predict_flight` | Labels the entire flight area with the model | planned |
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

## Older notebooks

`saltmarsh_pansharpen_pipeline_v2.ipynb` and `salt_marsh_crab_unet_wellfleet_model1_training_v2.ipynb`
at the top of the repository are the notebooks this sequence replaces. They are left as they were.
