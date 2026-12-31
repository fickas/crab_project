"""Stand in for the labelers: make label files from the imagery itself, to test the pipeline end to end.

Nothing here is ground truth. Classes are assigned by simple rules on the sharpened raster (how green a
place is and how far it is from a creek), so a model has something real to learn, and each pretend labeler
draws a little differently, so the merge step has disagreements to find. Every polygon carries the note
"synthetic".

The files go into their own track: a second manifest (flight name plus "_synthetic") that points at the
same imagery but at its own returned-labels folder and its own ground-truth folder. The flight's real
manifest and real folders are not touched.

Requires: numpy, scipy, scikit-image, rasterio, geopandas, shapely.
"""
import copy
import datetime
import json
import os
import shutil
import zipfile
import zlib

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio import features
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from shapely.geometry import box, shape
from shapely.ops import unary_union

NOTE = "synthetic"
KEEP = ("flight", "written", "case", "decision", "band_order", "roles", "detection", "checks", "outputs", "notes",
        "inventory", "sharpening", "labeling")          # what the synthetic track inherits from the real manifest


def _slug(name):
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")


# ----------------------------------------------------------------------------------------------------------
# the separate track
# ----------------------------------------------------------------------------------------------------------
def make_track(manifest_path, label_dir, suffix="_synthetic"):
    """Write the synthetic track's manifest next to the real one and return (its path, its contents).

    The copy keeps everything about the imagery and the labeling packages, and redirects where label files
    come back to (label_dir/returned) and where the ground truth is written (label_dir). Results already
    recorded in an existing synthetic manifest are kept; they are stale once labels are regenerated.
    """
    with open(manifest_path) as f:
        real = json.load(f)
    if real.get("synthetic"):
        raise ValueError(f"{manifest_path} is already a synthetic manifest; give the flight's real one")
    if not real.get("labeling"):
        raise ValueError("the manifest has no labeling packages recorded yet; run 03_labeling_package first")
    syn = {k: copy.deepcopy(real[k]) for k in KEEP if k in real}
    syn["flight"] = real["flight"] + suffix
    syn["labeling"]["returned_dir"] = f"{label_dir}/returned"
    syn["labeling"]["label_dir"] = label_dir
    syn["synthetic"] = dict(
        note="Labels in this track were generated from the imagery by S1_synthetic_labels. No person drew them.",
        real_manifest=manifest_path, made=datetime.datetime.now().isoformat(timespec="seconds"))
    path = os.path.join(os.path.dirname(manifest_path), f"{syn['flight']}_manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        stale = [k for k in old if k not in syn]
        for k in stale:
            syn[k] = old[k]
        if stale:
            print(f"note: {os.path.basename(path)} already records {stale}; rerun 04 onward after new labels are written")
    os.makedirs(f"{label_dir}/returned", exist_ok=True)
    with open(path, "w") as f:
        json.dump(syn, f, indent=2)
    return path, syn


# ----------------------------------------------------------------------------------------------------------
# classes from the imagery
# ----------------------------------------------------------------------------------------------------------
def _otsu(v):
    from skimage.filters import threshold_otsu
    return float(threshold_otsu(v))


def read_scene(block, res_m=0.20, red=3, nir=5):
    """A small copy of one block: NDVI and a mask of where there is imagery, at res_m per pixel."""
    with rasterio.open(block["sharp_5band"]) as src:
        k = max(1.0, res_m / src.res[0])
        h, w = max(1, int(round(src.height / k))), max(1, int(round(src.width / k)))
        a = src.read([red, nir], out_shape=(2, h, w), resampling=Resampling.average, masked=True).astype("float32")
        transform = src.transform * Affine.scale(src.width / w, src.height / h)
        crs = src.crs
    valid = ~np.ma.getmaskarray(a).any(0)
    r, n = a[0].filled(0), a[1].filled(0)
    valid &= (r + n) > 0
    ndvi = np.where(valid, (n - r) / np.maximum(n + r, 1), 0).astype("float32")
    return dict(id=str(block["id"]), ndvi=ndvi, valid=valid, transform=transform, crs=crs, res=transform.a)


def classify(scene, classes, seed=0, bank_m=2.5, creek_min_m2=150.0, patch_m2=(1.0, 300.0)):
    """Assign every pixel a class code by rule. Returns a uint8 array (0 where there is no imagery).

    creek, flats  : large bare areas                                -> other
    platform      : vegetation more than bank_m from a creek        -> other
    bank          : vegetation within bank_m of a creek, split by how green it is
                    greenest -> healthy_bank, middle -> eroding_non_crab, barest and nearest -> crab_edge
    collapsed     : bare ground at the creek's edge, in scattered stretches
    crab_platform : small bare patches out on the platform
    """
    ndvi, valid, res = scene["ndvi"], scene["valid"], scene["res"]
    rng = np.random.default_rng(seed + sum(map(ord, scene["id"])))
    px = lambda m: max(1, int(round(m / res)))
    veg = valid & (ndvi > _otsu(ndvi[valid]))
    bare = valid & ~veg
    opened = ndi.binary_opening(bare, iterations=px(0.5))
    lab, n = ndi.label(opened)
    big = np.flatnonzero(ndi.sum(opened, lab, range(1, n + 1)) * res * res >= creek_min_m2) + 1
    creek = ndi.binary_dilation(np.isin(lab, big), iterations=px(0.5) + 1) & bare
    d_creek = ndi.distance_transform_edt(~creek) * res          # distance of every other pixel from a creek
    d_veg = ndi.distance_transform_edt(~veg) * res              # distance of bare pixels from vegetation
    smooth = ndi.gaussian_filter(ndvi, px(0.5))
    bank = veg & (d_creek <= bank_m)
    out = np.zeros(ndvi.shape, "uint8")
    out[valid] = classes["other"]
    if bank.any():
        q1, q2 = np.percentile(smooth[bank], [30, 65])
        out[bank & (smooth >= q2)] = classes["healthy_bank"]
        out[bank & (smooth < q2)] = classes["eroding_non_crab"]
        out[bank & (smooth < q1) & (d_creek <= 0.6 * bank_m)] = classes["crab_edge"]
    stretch = ndi.gaussian_filter(rng.normal(size=ndvi.shape).astype("float32"), px(6.0))
    stretch /= stretch.std() + 1e-9
    out[creek & (d_veg <= 0.8) & (stretch > 0.9)] = classes["collapsed"]
    small = bare & ~creek
    lab, n = ndi.label(small)
    if n:
        area = ndi.sum(small, lab, range(1, n + 1)) * res * res
        far = ndi.minimum(d_creek, lab, range(1, n + 1)) > bank_m + 1.5
        ok = np.flatnonzero((area >= patch_m2[0]) & (area <= patch_m2[1]) & far) + 1
        out[np.isin(lab, ok)] = classes["crab_platform"]
    return out


# ----------------------------------------------------------------------------------------------------------
# what each pretend labeler draws
# ----------------------------------------------------------------------------------------------------------
def _centers(mask, transform, n, rng, spacing_px):
    """Up to n pixel centers drawn from mask, kept apart by spacing_px, as map coordinates."""
    rr, cc = np.nonzero(mask)
    pts = []
    for i in rng.permutation(len(rr))[: 60 * max(n, 1)]:
        if len(pts) >= n:
            break
        if all((rr[i] - r) ** 2 + (cc[i] - c) ** 2 >= spacing_px ** 2 for r, c in pts):
            pts.append((rr[i], cc[i]))
    return [transform * (c + 0.5, r + 0.5) for r, c in pts]


def _in(geom, scene):
    """Raster mask of a geometry on the scene's grid."""
    if geom.is_empty:
        return np.zeros(scene["valid"].shape, bool)
    return features.geometry_mask([geom], scene["valid"].shape, scene["transform"], invert=True)


def _draw(cls, scene, square, classes, min_m2=0.5):
    """Polygons for one square: the square itself as 'other', and every damaged or bank feature on top."""
    res, T = scene["res"], scene["transform"]
    window = _in(square, scene)
    out = [(classes["other"], square)]
    codes = np.where(window & (cls != classes["other"]), cls, 0).astype("uint8")
    for geom, code in features.shapes(codes, mask=codes > 0, transform=T, connectivity=8):
        g = shape(geom).buffer(0).simplify(0.75 * res)
        if g.area >= min_m2:
            out.append((int(code), g))
    return out


def labeler_polygons(name, index, regions, overlaps, scenes, maps, classes, seed=0, patch_m=20.0, per_ha=3.0,
                     negatives=3, disagree=0.12):
    """Everything one pretend labeler draws, as a GeoDataFrame in the imagery's CRS.

    Squares of patch_m are placed where banks are (per_ha of them per hectare of region), two more in every
    band shared with a neighbor (the same two for both people), and a few plain 'other' squares on the
    platform. Each labeler traces edges a little inside or outside the truth, and gives about disagree of the
    polygons the class next door.
    """
    rng = np.random.default_rng([seed, index])
    style = (-0.10, 0.0, 0.10, 0.05)[index % 4]                  # how far outside the true edge this person traces
    near = {"healthy_bank": "eroding_non_crab", "eroding_non_crab": "crab_edge", "crab_edge": "collapsed",
            "collapsed": "crab_edge", "crab_platform": "other"}
    by_code = {v: k for k, v in classes.items()}
    mine = unary_union(list(regions[regions.labeler == name].geometry))
    rows = []
    for sc in scenes:
        cls, T, res = maps[sc["id"]], sc["transform"], sc["res"]
        here = _in(mine, sc) & sc["valid"]
        if not here.any():
            continue
        banky = here & np.isin(cls, [classes[c] for c in classes if c != "other"])
        n = int(round(per_ha * here.sum() * res * res / 1e4))
        squares = [box(x - patch_m / 2, y - patch_m / 2, x + patch_m / 2, y + patch_m / 2)
                   for x, y in _centers(banky, T, n, rng, patch_m / res)]
        for _, band in overlaps.iterrows():                     # shared bands: both neighbors get the same squares
            if name not in band.labelers.split(" + "):
                continue
            both = np.random.default_rng([seed, zlib.crc32(f"{band.labelers}|{sc['id']}".encode())])
            inside = _in(band.geometry, sc) & banky
            squares += [box(x - patch_m / 4, y - patch_m / 4, x + patch_m / 4, y + patch_m / 4)
                        for x, y in _centers(inside, T, 2, both, patch_m / res)]
        for sq in squares:
            for code, g in _draw(cls, sc, sq.intersection(mine.buffer(1.0)), classes):
                cname = by_code[code]
                if cname != "other":
                    g = g.buffer(style).buffer(0)
                    if rng.random() < disagree:
                        cname = near[cname]
                if not g.is_empty and g.area > 0.2:
                    rows.append(dict(Class=classes[cname], class_name=cname, geometry=g))
        plain = here & (cls == classes["other"]) & ~ndi.binary_dilation(banky, iterations=max(1, int(6 / res)))
        for x, y in _centers(plain, T, negatives, rng, 2 * patch_m / res):
            sq = box(x - patch_m / 2, y - patch_m / 2, x + patch_m / 2, y + patch_m / 2).intersection(mine)
            if sq.area > 1.0:
                rows.append(dict(Class=classes["other"], class_name="other", geometry=sq))
    crs = scenes[0]["crs"]
    g = gpd.GeoDataFrame(rows, columns=["Class", "class_name", "geometry"], geometry="geometry", crs=crs)
    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geometry.geom_type == "Polygon"].reset_index(drop=True)
    g["labeler"], g["note"] = name, NOTE
    return g


# ----------------------------------------------------------------------------------------------------------
# the files a person would send back, in the variety people send
# ----------------------------------------------------------------------------------------------------------
def write_returned(g, name, returned_dir, fmt="gpkg"):
    """Write one labeler's file. fmt: "gpkg" (as the package makes it: layer labels, class codes),
    "shp" (a zipped shapefile with class codes), "geojson" (class names, in longitude and latitude),
    "kml" (class names in the Name field). Returns the path written.
    """
    os.makedirs(returned_dir, exist_ok=True)
    stem = f"labels_{_slug(name)}"
    for old in os.listdir(returned_dir):                       # one file per person: clear this person's earlier one
        if old.rsplit(".", 1)[0] == stem:
            os.remove(os.path.join(returned_dir, old))
    if fmt == "shp" and g.Class.max() < 6:
        fmt = "shp_names"                                      # codes 1-5 alone could be read as ids 0-5; names cannot
    if fmt == "gpkg":
        path = f"{returned_dir}/{stem}.gpkg"
        g[["Class", "note", "labeler", "geometry"]].to_file(path, layer="labels", driver="GPKG")
    elif fmt in ("shp", "shp_names"):
        tmp = f"{returned_dir}/_{stem}_shp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        cols = ["Class", "note", "labeler", "geometry"] if fmt == "shp" else ["class_name", "note", "labeler", "geometry"]
        g[cols].to_file(f"{tmp}/{stem}.shp", driver="ESRI Shapefile")
        path = f"{returned_dir}/{stem}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(os.listdir(tmp)):
                z.write(f"{tmp}/{f}", f)
        shutil.rmtree(tmp)
    elif fmt == "geojson":
        path = f"{returned_dir}/{stem}.geojson"
        g.to_crs("EPSG:4326").rename(columns={"class_name": "class"})[["class", "note", "labeler", "geometry"]].to_file(path, driver="GeoJSON")
    elif fmt == "kml":
        path = f"{returned_dir}/{stem}.kml"
        k = g.to_crs("EPSG:4326").rename(columns={"class_name": "Name"})[["Name", "geometry"]]
        try:
            k.to_file(path, driver="KML")
        except Exception as e:                                  # some installs cannot write KML
            print(f"  {name}: KML could not be written here ({type(e).__name__}); wrote a GeoPackage instead")
            if os.path.exists(path):
                os.remove(path)
            return write_returned(g, name, returned_dir, "gpkg")
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return path


def make_labels(syn_manifest, classes, formats=("gpkg", "shp", "geojson", "kml"), seed=0, res_m=0.20, **kw):
    """Generate and write every labeler's file for a synthetic track. Returns (table, {name: GeoDataFrame}, scenes, maps)."""
    import pandas as pd
    if not syn_manifest.get("synthetic"):
        raise ValueError("this is not a synthetic manifest; make one with make_track() first")
    lab = syn_manifest["labeling"]
    regions = gpd.read_file(lab["regions_file"], layer="regions")
    try:
        overlaps = gpd.read_file(lab["regions_file"], layer="overlaps")
    except Exception:
        overlaps = gpd.GeoDataFrame({"labelers": []}, geometry=[], crs=regions.crs)
    scenes = [read_scene(b, res_m) for b in syn_manifest["outputs"]["blocks"]]
    maps = {s["id"]: classify(s, classes, seed) for s in scenes}
    regions, overlaps = regions.to_crs(scenes[0]["crs"]), overlaps.to_crs(scenes[0]["crs"])
    by_code = {v: k for k, v in classes.items()}
    rows, drawn = [], {}
    people = [n for n, r in lab["labelers"].items() if not r.get("whole_flight")]
    for i, name in enumerate(people):
        g = labeler_polygons(name, i, regions, overlaps, scenes, maps, classes, seed=seed, **kw)
        if len(g) == 0:
            print(f"  {name}: no imagery in their regions; no file written")
            continue
        path = write_returned(g, name, lab["returned_dir"], formats[i % len(formats)])
        drawn[name] = g
        area = g.groupby("Class").geometry.apply(lambda s: s.area.sum())
        rows.append(dict(labeler=name, file=os.path.basename(path), polygons=len(g),
                         **{by_code[c]: round(float(area.get(c, 0.0)), 1) for c in sorted(by_code)}))
    return pd.DataFrame(rows), drawn, scenes, maps


def plot_labels(syn_manifest, drawn, palette, classes, max_px=1400):
    """The synthetic labels over the imagery, one panel per block."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from rasterio.plot import plotting_extent
    blocks = syn_manifest["outputs"]["blocks"]
    by_code = {v: k for k, v in classes.items()}
    fig, axes = plt.subplots(1, len(blocks), figsize=(9 * len(blocks), 9), squeeze=False)
    for ax, b in zip(axes[0], blocks):
        with rasterio.open(b["labeling_rgb"]) as src:
            f = max(1, max(src.width, src.height) // max_px)
            img = src.read([1, 2, 3], out_shape=(3, src.height // f, src.width // f), resampling=Resampling.nearest)
            ax.imshow(np.moveaxis(img, 0, -1), extent=plotting_extent(src))
            bx = box(*src.bounds)
        for name, g in drawn.items():
            g = g[g.intersects(bx)]
            for code in sorted(by_code):
                part = g[g.Class == code]
                if len(part):
                    rgb = [int(v) / 255 for v in palette[by_code[code]].split(",")]
                    part.plot(ax=ax, facecolor=rgb + [0.55], edgecolor=rgb, linewidth=0.6)
        ax.set_xlim(bx.bounds[0], bx.bounds[2]); ax.set_ylim(bx.bounds[1], bx.bounds[3])
        ax.set_title(f"block {b['id']}: synthetic labels"); ax.set_axis_off()
    axes[0][0].legend(handles=[Patch(color=[int(v) / 255 for v in palette[n].split(",")], label=n) for n in classes],
                      loc="upper left", fontsize=9)
    plt.tight_layout(); plt.show()
