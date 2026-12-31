"""End-to-end test of the synthetic track on a small made-up flight: S1_synthetic_labels, then 04_ground_truth.

Builds two blocks of fake marsh (creeks, vegetated platform, bare patches), records labeling regions for four
labelers the way 03_labeling_package does, generates the synthetic label files in four formats, and runs the
ground-truth steps on them.            usage: python tests/test_synthetic_labels.py [keep_dir]
"""
import json, os, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, rasterio, geopandas as gpd
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import synthetic_labels as sl, ground_truth as gt, labeling_package as lp

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
root = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(f"{root}/flight", exist_ok=True)
CLASSES, PALETTE = lp.class_scheme(f"{REPO}/marsh_utils.py")
RES, CRS = 0.05, "EPSG:6491"


def fake_block(bid, x0, y0, w_m, h_m, seed):
    rng = np.random.default_rng(seed)
    h, w = int(h_m / RES), int(w_m / RES)
    low = lambda s: ndi.gaussian_filter(rng.normal(size=(h, w)).astype("float32"), s / RES)
    a = low(9.0); a /= a.std()
    creek = np.abs(a) < 0.11                                    # winding channels a few meters wide
    b = low(1.2); b /= b.std()
    bare = (b > 2.0) & ~ndi.binary_dilation(creek, iterations=int(4 / RES))      # small bare patches on the platform
    d = ndi.distance_transform_edt(~creek) * RES
    c = low(5.0); c /= c.std()
    v = np.clip(0.95 - 0.55 * np.exp(-d / 1.2) * (c > -0.3), 0, 1)             # banks thin out toward the creek, in stretches
    v[creek | bare] = 0.03
    v = np.clip(v + 0.05 * rng.normal(size=v.shape), 0, 1).astype("float32")
    mud = dict(Blue=1400, Green=1700, Red=1900, RE=2000, NIR=2100); veg = dict(Blue=500, Green=800, Red=600, RE=1500, NIR=2600)
    bands = np.stack([(v * veg[k] + (1 - v) * mud[k]) for k in mud]).astype("uint16")
    valid = np.ones((h, w), bool); valid[: int(8 / RES), : int(12 / RES)] = False       # a corner with no imagery
    T = from_origin(x0, y0 + h_m, RES, RES)
    prof = dict(driver="GTiff", width=w, height=h, crs=CRS, transform=T, tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    paths = dict(sharp_5band=f"{root}/flight/ps_block{bid}_5band.tif", labeling_rgb=f"{root}/flight/ps_block{bid}_rgb.tif", pan=f"{root}/flight/pan_block{bid}.tif")
    with rasterio.open(paths["sharp_5band"], "w", count=5, dtype="uint16", nodata=65535, **prof) as dst:
        dst.write(np.where(valid, bands, 65535).astype("uint16")); dst.descriptions = ("Blue", "Green", "Red", "Red edge", "NIR")
        dst.build_overviews([2, 4, 8], Resampling.average)
    rgb = np.clip(bands[[2, 1, 0]] / 2200 * 255, 1, 255).astype("uint8") * valid
    with rasterio.open(paths["labeling_rgb"], "w", count=3, dtype="uint8", nodata=0, **prof) as dst:
        dst.write(rgb); dst.build_overviews([2, 4, 8], Resampling.average)
    with rasterio.open(paths["pan"], "w", count=1, dtype="uint16", nodata=65535, **prof) as dst:
        dst.write(np.where(valid, bands.mean(0), 65535).astype("uint16"), 1)
    return dict(id=str(bid), bounds=[x0, y0, x0 + w_m, y0 + h_m], **paths)


blocks = [fake_block(1, 324000.0, 850000.0, 140.0, 110.0, 1), fake_block(2, 324200.0, 849800.0, 100.0, 120.0, 2)]
names = ["labeler_1", "labeler_2", "labeler_3", "labeler_4"]
reg = lp.even_regions(blocks, names, overlap_m=10.0, crs=CRS)
pk = f"{root}/labels/packages"; os.makedirs(f"{pk}/returned", exist_ok=True)
reg["regions"].to_file(f"{pk}/labeling_regions_used.gpkg", layer="regions", driver="GPKG")
lp.find_overlaps(reg["regions"]).to_file(f"{pk}/labeling_regions_used.gpkg", layer="overlaps", driver="GPKG")
real = dict(flight="test_flight", case="unsharpened", decision=dict(status="ready", next="03"), band_order=["Blue", "Green", "Red", "Red edge", "NIR"],
            outputs=dict(blocks=blocks, written_by="test"),
            labeling=dict(package_dir=pk, regions_file=f"{pk}/labeling_regions_used.gpkg", returned_dir=f"{pk}/returned",
                          labelers={n: dict(folder=f"{pk}/{n}", whole_flight=False) for n in names}),
            ground_truth=dict(path="REAL-GT-MUST-NOT-BE-COPIED"))
real_path = f"{root}/flight/test_flight_manifest.json"
json.dump(real, open(real_path, "w"), indent=2)
before = open(real_path).read()

# ---- S1: the separate track, then the label files ----
syn_dir = f"{root}/labels/synthetic"
syn_path, syn = sl.make_track(real_path, syn_dir)
assert os.path.basename(syn_path) == "test_flight_synthetic_manifest.json" and syn["flight"] == "test_flight_synthetic"
assert "ground_truth" not in syn and syn["labeling"]["returned_dir"] == f"{syn_dir}/returned" and syn["labeling"]["label_dir"] == syn_dir
assert open(real_path).read() == before, "the real manifest was changed"
table, drawn, scenes, maps = sl.make_labels(syn, CLASSES, seed=0)
print(table.to_string(index=False))
for s in scenes:
    m = maps[s["id"]]; tot = (m > 0).sum()
    print(f"block {s['id']} class map at {s['res']:.2f} m:", {n: f"{100 * (m == c).sum() / tot:.1f}%" for n, c in CLASSES.items()})
assert len(table) == 4 and set(os.path.splitext(f)[1] for f in table.file) == {".gpkg", ".zip", ".geojson", ".kml"}
assert os.listdir(f"{pk}/returned") == [], "synthetic files landed in the real returned folder"
assert all(table[c].sum() > 0 for c in CLASSES), "a class never appears in the synthetic labels"
for name, g in drawn.items():                                     # everyone stays inside their own regions
    mine = unary_union(list(reg["regions"][reg["regions"].labeler == name].geometry)).buffer(1.5)
    assert g.within(mine).all(), f"{name} drew outside their regions"
t2, _, _, _ = sl.make_labels(syn, CLASSES, seed=0)
assert t2.equals(table), "the same seed gave different labels"

# ---- 04: the ground-truth steps on those files ----
work = f"{root}/work"; os.makedirs(work, exist_ok=True)
with rasterio.open(blocks[0]["labeling_rgb"]) as src: crs = src.crs.to_wkt()
footprint = unary_union([box(*b["bounds"]) for b in blocks])
lab = syn["labeling"]; people = list(lab["labelers"])
plans = [gt.inspect_file(r, CLASSES, work, None, {}) for r in gt.find_returned(lab["returned_dir"], people)]
print(gt.files_table(plans, people).to_string(index=False))
assert len(plans) == 4 and not [p["file"] for p in plans if p["problem"]], "04 could not read a synthetic file unaided"
labels, fixes = gt.read_labels(plans, CLASSES, crs, footprint, gpd.read_file(lab["regions_file"], layer="regions"))
summary, tab, disputes = gt.compare(labels, CLASSES)
print(summary.to_string(index=False)); print(f"{len(labels)} polygons from {labels.labeler.nunique()} people; {len(disputes)} disputed places, {disputes.area_m2.sum():.1f} m2")
assert labels.labeler.nunique() == 4 and len(summary) > 0 and len(disputes) > 0, "neighbors did not overlap or never disagreed"
truth, still_open = gt.build(labels, disputes, gt.read_decisions(f"{syn_dir}/review.gpkg", CLASSES, crs), CLASSES, syn["flight"])
gt.write_outputs(truth, still_open, gt.read_decisions(f"{syn_dir}/review.gpkg", CLASSES, crs), CLASSES, f"{syn_dir}/gt_labeled.gpkg", f"{syn_dir}/review.gpkg", work)
ct = gt.class_table(truth, CLASSES, 100.0); print(ct.to_string(index=False))
assert os.path.exists(f"{syn_dir}/gt_labeled.gpkg") and not os.path.exists(f"{root}/labels/gt_labeled.gpkg")
print("kept in", root); print("ALL PASSED")
