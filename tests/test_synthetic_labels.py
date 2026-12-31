"""End-to-end test of the synthetic track on a small made-up flight: 03, S1_synthetic_labels, then 04.

Builds two blocks of fake marsh (creeks, vegetated platform, bare patches) and runs both ways of working:
  everyone : one package for all (03's build_shared_package); experts draw positives anywhere, some in their
             own words; a team member adds covered outlines; the ground-truth steps place all of it
  regions  : four labelers with assigned regions, files in four formats, disagreements between neighbors
usage: python tests/test_synthetic_labels.py [keep_dir]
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
from labeling_rgb import make_labeling_rgb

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
    make_labeling_rgb(paths["sharp_5band"], paths["labeling_rgb"], bands=(3, 2, 1), shared=True)      # as 02 makes it
    with rasterio.open(paths["pan"], "w", count=1, dtype="uint16", nodata=65535, **prof) as dst:
        dst.write(np.where(valid, bands.mean(0), 65535).astype("uint16"), 1)
    return dict(id=str(bid), bounds=[x0, y0, x0 + w_m, y0 + h_m], **paths)


blocks = [fake_block(1, 324000.0, 850000.0, 140.0, 110.0, 1), fake_block(2, 324200.0, 849800.0, 100.0, 120.0, 2)]
with rasterio.open(blocks[0]["labeling_rgb"]) as src: crs = src.crs.to_wkt()
footprint = unary_union([box(*b["bounds"]) for b in blocks])
base = dict(flight="test_flight", case="unsharpened", decision=dict(status="ready", next="03"), band_order=["Blue", "Green", "Red", "Red edge", "NIR"],
            outputs=dict(blocks=blocks, written_by="test"), ground_truth=dict(path="REAL-GT-MUST-NOT-BE-COPIED"))


def ground_truth_steps(syn, syn_dir, aliases=None):
    """What 04_ground_truth does, step for step."""
    work = f"{root}/work"; os.makedirs(work, exist_ok=True)
    lab = syn["labeling"]; people = list(lab["labelers"])
    plans = [gt.inspect_file(r, CLASSES, work, None, aliases or {}) for r in gt.find_returned(lab["returned_dir"], people)]
    table = gt.files_table(plans, people); print(table.drop(columns=["crs", "format"]).to_string(index=False))
    assert not [p["file"] for p in plans if p["problem"]], "04 could not read a synthetic file unaided"
    regions = gpd.read_file(lab["regions_file"], layer="regions") if lab.get("regions_file") else None
    labels, fixes = gt.read_labels(plans, CLASSES, crs, footprint, regions, aliases=aliases)
    covered = gt.read_covered(plans, crs, footprint)
    summary, tab, disputes = gt.compare(labels, CLASSES)
    dec = gt.read_decisions(f"{syn_dir}/review.gpkg", CLASSES, crs)
    truth, still_open = gt.build(labels, disputes, dec, CLASSES, syn["flight"], covered=covered)
    gt.write_outputs(truth, still_open, dec, CLASSES, f"{syn_dir}/gt_labeled.gpkg", f"{syn_dir}/review.gpkg", work)
    return dict(plans=plans, table=table, labels=labels, fixes=fixes, covered=covered, summary=summary, disputes=disputes, truth=truth)


# =========================================================== everyone: one package, no assigned areas
print("\n===== everyone =====")
pk = f"{root}/labels/packages"
record = lp.build_shared_package(blocks, pk, f"{root}/pkwork", "test_flight", CLASSES, PALETTE, names=["SF"])
print(lp.check_packages(record).to_string(index=False))
assert record["assign"] == "everyone" and os.path.exists(f"{pk}/everyone/labeling.qgs") and os.path.exists(f"{pk}/everyone/labels_YOURNAME.gpkg")
real_path = f"{root}/flight/test_flight_manifest.json"
json.dump(dict(base, labeling=record), open(real_path, "w"), indent=2)
before = open(real_path).read()
syn_dir = f"{root}/labels/synthetic"
PEOPLE = ["expert_A", "expert_B", "expert_C", "team_member"]
syn_path, syn = sl.make_track(real_path, syn_dir, people=PEOPLE)
assert syn["flight"] == "test_flight_synthetic" and "ground_truth" not in syn and list(syn["labeling"]["labelers"]) == PEOPLE
assert open(real_path).read() == before, "the real manifest was changed"
table, drawn, scenes, maps, covered = sl.make_labels(syn, CLASSES, seed=0)
print(table.to_string(index=False))
words = sl.own_wording(drawn); print("experts' own wording:", words)
assert list(table.labeler) == PEOPLE and table.other[:3].sum() == 0, "experts should not label 'other'"
assert words and table.covered_outlines.iloc[3] > 0 and table.polygons.iloc[3] == 0
assert all(g.dropna(subset=["Class"]).Class.min() > CLASSES["other"] for g in drawn.values())
assert os.listdir(f"{pk}/returned") == [], "synthetic files landed in the real returned folder"
r1 = ground_truth_steps(syn, syn_dir)                                          # nothing said about the experts' own words
assert r1["table"][r1["table"].labeler == "team_member"].classes_as.iloc[0] == "outlines only"
assert int(r1["fixes"].no_class.sum()) == sum(words.values()) and int(r1["fixes"].own_class.sum()) == 0
aliases = {"slumped block": "collapsed", "burrowed edge": "crab_edge", "undercut bank": "crab_edge",
           "bare patch with burrows": "crab_platform", "wave-cut bank": "eroding_non_crab"}
r2 = ground_truth_steps(syn, syn_dir, aliases)                                 # and with them placed
t = r2["truth"]
assert int(r2["fixes"].own_class.sum()) == sum(words.values()) and int(r2["fixes"].no_class.sum()) == 0
assert len(r2["labels"]) == len(r1["labels"]) + sum(words.values())
assert set(words) <= set(t.subtype.dropna()), "an expert's wording was lost on the way to the ground truth"
cov = t[t.method == "covered"]
print(f"ground truth: {len(t)} polygons; from covered outlines: {len(cov)} 'other' polygons, {cov.area.sum():.0f} m2; "
      f"disputes between experts: {len(r2['disputes'])}")
assert len(cov) > 0 and set(cov.class_name) == {"other"} and set(cov.labeler) == {"team_member"}
labeled = unary_union(list(r2["labels"].geometry))
assert cov.intersection(labeled).area.sum() < 0.01 * cov.area.sum(), "a covered outline overrode someone's label"
assert "team_member" not in set(r2["disputes"].labeler_a) | set(r2["disputes"].labeler_b), "an outline raised a dispute"
assert set(t[t.method == "hand"].class_name) >= {"crab_edge", "collapsed", "healthy_bank"} and "other" in set(t.class_name)
assert os.path.exists(f"{syn_dir}/gt_labeled.gpkg") and not os.path.exists(f"{root}/labels/gt_labeled.gpkg")
t2, *_ = sl.make_labels(syn, CLASSES, seed=0)
assert t2.equals(table), "the same seed gave different labels"

# =========================================================== regions: assigned areas, four formats
print("\n===== regions =====")
names = ["labeler_1", "labeler_2", "labeler_3", "labeler_4"]
reg = lp.even_regions(blocks, names, overlap_m=10.0, crs=CRS)
pk2 = f"{root}/labels_r/packages"; os.makedirs(f"{pk2}/returned", exist_ok=True)
reg["regions"].to_file(f"{pk2}/labeling_regions_used.gpkg", layer="regions", driver="GPKG")
lp.find_overlaps(reg["regions"]).to_file(f"{pk2}/labeling_regions_used.gpkg", layer="overlaps", driver="GPKG")
real2 = f"{root}/flight/test_flight_r_manifest.json"
json.dump(dict(base, flight="test_flight_r", labeling=dict(
    assign="regions", package_dir=pk2, regions_file=f"{pk2}/labeling_regions_used.gpkg", returned_dir=f"{pk2}/returned",
    labelers={n: dict(folder=f"{pk2}/{n}", whole_flight=False) for n in names})), open(real2, "w"), indent=2)
syn_dir2 = f"{root}/labels_r/synthetic"
_, syn2 = sl.make_track(real2, syn_dir2)
table, drawn, scenes, maps, covered = sl.make_labels(syn2, CLASSES, seed=0)
print(table.to_string(index=False))
assert covered is None and len(table) == 4 and set(os.path.splitext(f)[1] for f in table.file) == {".gpkg", ".zip", ".geojson", ".kml"}
assert all(table[c].sum() > 0 for c in CLASSES), "a class never appears in the synthetic labels"
for name, g in drawn.items():
    mine = unary_union(list(reg["regions"][reg["regions"].labeler == name].geometry)).buffer(1.5)
    assert g.within(mine).all(), f"{name} drew outside their regions"
r3 = ground_truth_steps(syn2, syn_dir2)
print(r3["summary"].to_string(index=False))
assert r3["labels"].labeler.nunique() == 4 and len(r3["summary"]) > 0 and len(r3["disputes"]) > 0, "neighbors never overlapped or never disagreed"
print("kept in", root); print("ALL PASSED")
