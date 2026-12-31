"""Build one QGIS labeling package per labeler from a flight's sharpened rasters.

A package is a folder a labeler copies to their own computer. It holds

    <name>_labeling.qgs      QGIS project: opens with everything loaded and styled
    labels_<name>.gpkg       their label file (empty layer "labels" with a class dropdown), plus the outlines
                             of their regions, the bands they share with neighbors, and the area left out
    imagery/                 8-bit views of each block, cut to their regions
    HOW_TO_LABEL.html        a short guide

The labeler returns only labels_<name>.gpkg.

The class scheme is passed in (codes, names, colors), so marsh_utils stays its single source of truth.
Requires: numpy, rasterio, geopandas, shapely, GDAL python bindings (osgeo).
"""
import datetime
import html
import math
import os
import re
import shutil
import sqlite3

import geopandas as gpd
import numpy as np
import rasterio
from osgeo import gdal, ogr, osr
from rasterio.enums import Resampling
from shapely.geometry import box
from shapely.ops import unary_union

from labeling_rgb import make_labeling_rgb

gdal.UseExceptions()

VIEW_TITLES = {"rgb": "true color", "cir": "color infrared", "pan": "pan"}
QGIS_VERSION = "3.34.0-Prizren"                 # format the project is written in; newer QGIS opens it as is
REGION_COLOR, OVERLAP_COLOR, EXCLUDED_COLOR, CALIBRATION_COLOR = "255,235,0", "0,200,255", "255,60,60", "255,255,255"
COVERED_COLOR = "120,255,120"
ANYONE = "YOURNAME"                             # stands for the labeler in the file anyone can use
ANYONE_EXPR = "coalesce(@user_full_name, @user_account_name)"      # QGIS fills in the computer user's name


def slug(name):
    """A labeler's name as it appears in file names."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")
    if not s:
        raise ValueError(f"labeler name {name!r} has no letters or digits")
    return s


def class_scheme(marsh_utils_path):
    """The class scheme from marsh_utils.py, read without importing it (importing needs torch and the model
    libraries, which this step does not). Returns ({class name: code in label files}, {class name: "r,g,b"}).
    """
    import ast
    ns = {}
    with open(marsh_utils_path) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("CLASS_NAMES", "CLASSES", "DEFAULT_PALETTE"):
            exec(compile(ast.Module([node], []), marsh_utils_path, "exec"), ns)
    missing = [k for k in ("CLASS_NAMES", "CLASSES", "DEFAULT_PALETTE") if k not in ns]
    if missing:
        raise ValueError(f"{marsh_utils_path} does not define {missing}")
    palette = {name: rgba.rsplit(",", 1)[0] for name, rgba in ns["DEFAULT_PALETTE"].values()}
    classes = dict(sorted(ns["CLASSES"].items(), key=lambda kv: kv[1]))
    if set(classes) != set(palette):
        raise ValueError(f"classes {sorted(classes)} and palette {sorted(palette)} disagree in {marsh_utils_path}")
    return classes, palette


# ----------------------------------------------------------------------------------------------------------
# regions
# ----------------------------------------------------------------------------------------------------------
def block_boxes(blocks):
    """{block id: shapely box} from the manifest's outputs.blocks."""
    return {str(b["id"]): box(*b["bounds"]) for b in blocks}


def even_regions(blocks, names, overlap_m=10.0, crs=None):
    """Split every block into one strip per labeler, across its long side, sharing overlap_m along each line.

    The strip order rotates from block to block, so nobody gets the same position twice.
    Use this when no hand-drawn regions exist; draw your own when parts of the marsh differ a lot in bank.
    """
    rows, n = [], len(names)
    for k, (bid, bx) in enumerate(block_boxes(blocks).items()):
        x0, y0, x1, y1 = bx.bounds
        wide = (x1 - x0) >= (y1 - y0)
        lo, hi = (x0, x1) if wide else (y0, y1)
        cuts = np.linspace(lo, hi, n + 1)
        for i in range(n):
            a = cuts[i] - (overlap_m / 2 if i > 0 else 0)
            b = cuts[i + 1] + (overlap_m / 2 if i < n - 1 else 0)
            geom = box(a, y0, b, y1) if wide else box(x0, a, x1, b)
            rows.append(dict(labeler=names[(i + k) % n], piece=f"block {bid} strip {i + 1} of {n}", geometry=geom))
    return dict(regions=gpd.GeoDataFrame(rows, crs=crs), excluded=None, calibration=None)


def read_regions(path, rename=None, labeler_field=None):
    """Read the labeling regions from any vector file GDAL can open (GeoPackage, shapefile, GeoJSON, KML).

    A multi-layer file uses its layer "regions", and optionally "excluded" (area nobody labels) and
    "calibration" (area everybody labels). A single-layer file is the regions. The layer needs a field naming
    the labeler: "labeler" by default, else the first of a few common names found, else labeler_field.
    rename maps names in the file to real ones.
    """
    import pyogrio
    layers = [str(l[0]) for l in pyogrio.list_layers(path)]
    if "regions" in layers:
        name = "regions"
    elif len(layers) == 1:
        name = layers[0]
    else:
        raise ValueError(f"{path} has layers {layers}; name one of them 'regions'")
    reg = gpd.read_file(path, layer=name)
    reg = reg[reg.geometry.notna() & reg.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    if len(reg) == 0:
        raise ValueError(f"{path}, layer {name!r}: no polygons found")
    if reg.crs is None:
        raise ValueError(f"{path}, layer {name!r} has no coordinate system; set one in QGIS and save it again")
    lower = {c.lower(): c for c in reg.columns}
    field = labeler_field or next((lower[c] for c in ("labeler", "name", "person", "owner", "assigned") if c in lower), None)
    if field not in reg.columns:
        raise ValueError(f"no field naming the labeler in {list(reg.columns)}; pass labeler_field=")
    rename = rename or {}
    reg["labeler"] = [rename.get(str(v), str(v)) for v in reg[field]]
    if "piece" not in reg.columns:
        reg["piece"] = [f"piece {i + 1}" for i in range(len(reg))]
    out = dict(regions=reg[["labeler", "piece", "geometry"]].reset_index(drop=True), excluded=None, calibration=None)
    for extra in ("excluded", "calibration"):
        if extra in layers and extra != name:
            g = gpd.read_file(path, layer=extra)
            out[extra] = g if len(g) else None
    print(f"regions from {os.path.basename(path)} ({pyogrio.read_info(path, layer=name)['driver']}), layer {name!r}: "
          f"{len(reg)} pieces for {reg['labeler'].nunique()} labelers, CRS {reg.crs.to_string()}"
          + "".join(f"; has {k!r}" for k in ("excluded", "calibration") if out[k] is not None))
    return out


def find_overlaps(regions, min_area=1.0):
    """The bands two different labelers share, as a GeoDataFrame with a 'labelers' field."""
    rows, r = [], regions.reset_index(drop=True)
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            if r.labeler[i] == r.labeler[j]:
                continue
            g = r.geometry[i].intersection(r.geometry[j])
            if g.area > min_area:
                rows.append(dict(labelers=f"{r.labeler[i]} + {r.labeler[j]}", geometry=g))
    return gpd.GeoDataFrame(rows, columns=["labelers", "geometry"], geometry="geometry", crs=regions.crs)


def regions_table(reg, blocks):
    """One line per labeler: pieces and hectares of imagery, for a look before building."""
    boxes = unary_union(list(block_boxes(blocks).values()))
    rows = []
    for name, g in reg["regions"].groupby("labeler"):
        area = unary_union(list(g.geometry)).intersection(boxes).area / 1e4
        rows.append(dict(labeler=name, pieces=len(g), imagery_ha=round(area, 2), piece_names="; ".join(map(str, g.piece))))
    import pandas as pd
    return pd.DataFrame(rows)


def plot_regions(blocks, reg, max_px=1400):
    """Draw every labeler's regions over a small copy of the imagery, to check the layout before building."""
    import matplotlib.pyplot as plt
    from rasterio.plot import plotting_extent
    regions, boxes = reg["regions"], block_boxes(blocks)
    x0, y0, x1, y1 = unary_union(list(boxes.values())).bounds
    fig, ax = plt.subplots(figsize=(13, 13 * (y1 - y0) / (x1 - x0) + 0.6))
    for b in blocks:
        with rasterio.open(b["labeling_rgb"]) as src:
            f = max(1, max(src.width, src.height) // max_px)
            img = src.read(out_shape=(src.count, src.height // f, src.width // f), resampling=Resampling.nearest)
            m = src.dataset_mask(out_shape=(src.height // f, src.width // f))
            ax.imshow(np.dstack([img[0], img[1], img[2], m]), extent=plotting_extent(src))
    names = list(dict.fromkeys(regions.labeler))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, name in enumerate(names):
        g = regions[regions.labeler == name]
        g.boundary.plot(ax=ax, color=colors[i % 10], linewidth=2.2, label=str(name))
        for geom in g.geometry:
            c = geom.intersection(unary_union(list(boxes.values()))).representative_point()
            ax.annotate(str(name), (c.x, c.y), color="white", fontsize=11, ha="center", weight="bold",
                        bbox=dict(boxstyle="round", fc=colors[i % 10], ec="none", alpha=0.85))
    for key, color in (("excluded", "red"), ("calibration", "white")):
        if reg.get(key) is not None:
            reg[key].boundary.plot(ax=ax, color=color, linewidth=2, linestyle="--")
    pad = 0.02 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("labeling regions (red dashed: left out; white dashed: calibration area)")
    plt.show()


# ----------------------------------------------------------------------------------------------------------
# imagery
# ----------------------------------------------------------------------------------------------------------
_COG = ["COMPRESS=JPEG", "QUALITY=85", "BIGTIFF=IF_SAFER", "BLOCKSIZE=512", "NUM_THREADS=ALL_CPUS",
        "OVERVIEW_RESAMPLING=AVERAGE"]


def gray_view(src_path, out_path, limits=None, pct=(2, 98), band=1):
    """8-bit, JPEG-compressed, single-band COG of one band (the pan), with no-data carried as a mask.

    Same recipe as labeling_rgb.make_labeling_rgb, for one band. Returns the (lo, hi) stretch used, so every
    block of a flight can share it.
    """
    if limits is None:
        with rasterio.open(src_path) as src:
            f = max(1, max(src.width, src.height) // 4000)
            small = src.read(band, out_shape=(src.height // f, src.width // f), resampling=Resampling.nearest, masked=True)
        v = small.compressed()
        lo, hi = np.percentile(v[v > 0], pct)
        limits = (float(lo), float(hi))
    vrt = out_path + ".stretch.vrt"
    gdal.Translate(vrt, src_path, format="VRT", options=[
        "-ot", "Byte", "-a_nodata", "none", "-b", str(band), "-b", "mask", "-colorinterp", "gray,alpha",
        "-scale_1", str(limits[0]), str(limits[1]), "0", "255"])
    gdal.Translate(out_path, vrt, format="COG", creationOptions=_COG)
    os.remove(vrt)
    return limits


def crop_view(src_path, out_path, geom, margin_m=5.0):
    """Cut an 8-bit view to a region (plus a margin) on the source pixel grid; outside the region is masked.

    No resampling takes place: output pixels are source pixels. Returns the output bounds, or None when the
    region does not touch the raster.
    """
    with rasterio.open(src_path) as s:
        res, b, crs = s.transform.a, s.bounds, s.crs
    cut = geom.buffer(margin_m).intersection(box(*b))
    if cut.is_empty or cut.area < res * res:
        return None
    x0, y0, x1, y1 = cut.bounds
    c0, c1 = math.floor((x0 - b.left) / res), math.ceil((x1 - b.left) / res)
    r0, r1 = math.floor((b.top - y1) / res), math.ceil((b.top - y0) / res)
    bounds = (b.left + c0 * res, b.top - r1 * res, b.left + c1 * res, b.top - r0 * res)
    cutline, vrt = out_path + ".cut.gpkg", out_path + ".cut.vrt"
    gpd.GeoDataFrame(geometry=[cut], crs=crs).to_file(cutline, driver="GPKG")
    # the warper does not honor an internal mask band, so hand it the mask as an alpha band
    with_alpha = out_path + ".alpha.vrt"
    with rasterio.open(src_path) as s:
        n = s.count
    opts = sum((["-b", str(i)] for i in range(1, n + 1)), []) + ["-b", "mask", f"-colorinterp_{n + 1}", "alpha"]
    gdal.Translate(with_alpha, src_path, format="VRT", options=opts)
    gdal.Warp(vrt, with_alpha, format="VRT", outputBounds=bounds, xRes=res, yRes=res, resampleAlg="near",
              cutlineDSName=cutline, srcAlpha=True, dstAlpha=True)
    gdal.Translate(out_path, vrt, format="COG", creationOptions=_COG)
    for f in (cutline, vrt, with_alpha):
        os.remove(f)
    return [round(v, 4) for v in bounds]


def block_views(blocks, work_dir, views=("rgb", "pan"), rgb_bands=(3, 2, 1), cir_bands=(5, 3, 2)):
    """Whole-block 8-bit views to cut the labelers' imagery from: {block id: {view: path}}.

    "rgb" is the labeling raster already made upstream. "pan" and "cir" are made here, once per block, into
    work_dir, with one stretch shared by all blocks.
    """
    os.makedirs(work_dir, exist_ok=True)
    out, pan_lims, cir_lims = {}, None, None
    for b in blocks:
        bid, v = str(b["id"]), {}
        for view in views:
            if view == "rgb":
                v[view] = b["labeling_rgb"]
                continue
            dst = f"{work_dir}/block{bid}_{view}_view.tif"
            if view == "pan":
                if not os.path.exists(dst) or pan_lims is None:
                    pan_lims = gray_view(b["pan"], dst, limits=pan_lims)
            elif view == "cir":
                if not os.path.exists(dst) or cir_lims is None:
                    cir_lims = make_labeling_rgb(b["sharp_5band"], dst, bands=cir_bands, limits=cir_lims)
            else:
                raise ValueError(f"unknown view {view!r}; choose from {list(VIEW_TITLES)}")
            v[view] = dst
        out[bid] = v
    return out


# ----------------------------------------------------------------------------------------------------------
# QGIS styling (the same XML goes into the project and into the GeoPackage's default styles)
# ----------------------------------------------------------------------------------------------------------
def _x(s):
    return html.escape(str(s), quote=True)


def _fill_symbol(name, fill, line, width=0.5, fill_style="solid", line_style="solid"):
    props = dict(color=fill, style=fill_style, outline_color=line, outline_style=line_style,
                 outline_width=str(width), outline_width_unit="MM", joinstyle="bevel", offset="0,0", offset_unit="MM")
    opts = "".join(f'<Option name="{k}" value="{_x(v)}" type="QString"/>' for k, v in props.items())
    old = "".join(f'<prop k="{k}" v="{_x(v)}"/>' for k, v in props.items())      # read by QGIS before 3.26
    return (f'<symbol name="{_x(name)}" type="fill" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="SimpleFill" enabled="1" locked="0" pass="0"><Option type="Map">{opts}</Option>{old}</layer></symbol>')


def _labels_style(classes, palette, labeler, fields):
    """Renderer and form for the labels layer: one color per class, a dropdown for Class, automatic fields."""
    cats, syms = [], []
    for i, (name, code) in enumerate(classes.items()):
        rgb = palette[name]
        cats.append(f'<category symbol="{i}" value="{code}" label="{_x(name)}" render="true" type="long"/>')
        syms.append(_fill_symbol(i, f"{rgb},105", f"{rgb},255", 0.6))
    cats.append(f'<category symbol="{len(classes)}" value="" label="no class yet" render="true"/>')
    syms.append(_fill_symbol(len(classes), "255,255,255,60", "255,0,255,255", 0.8, line_style="dash"))
    renderer = ('<renderer-v2 type="categorizedSymbol" attr="Class" forceraster="0" symbollevels="0" enableorderby="0" '
                f'referencescale="-1"><categories>{"".join(cats)}</categories><symbols>{"".join(syms)}</symbols></renderer-v2>')
    vmap = "".join(f'<Option type="Map"><Option name="{_x(n)}" value="{c}" type="QString"/></Option>' for n, c in classes.items())
    widgets = dict(Class=f'<editWidget type="ValueMap"><config><Option type="Map"><Option name="map" type="List">{vmap}'
                         '</Option></Option></config></editWidget>',
                   labeler='<editWidget type="Hidden"><config><Option/></config></editWidget>',
                   drawn='<editWidget type="Hidden"><config><Option/></config></editWidget>',
                   fid='<editWidget type="Hidden"><config><Option/></config></editWidget>')
    plain = '<editWidget type="TextEdit"><config><Option/></config></editWidget>'
    fc = "".join(f'<field name="{f}">{widgets.get(f, plain)}</field>' for f in fields)
    who = ANYONE_EXPR if labeler is None else "'" + str(labeler).replace("'", "''") + "'"
    expr = dict(labeler=who, drawn="now()")
    defaults = "".join(f'<default field="{f}" expression="{_x(expr.get(f, ""))}" applyOnUpdate="0"/>' for f in fields)
    # strength 2 = soft: QGIS warns when Class is empty but lets it through, for a class of the person's own
    cons = "".join(f'<constraint field="{f}" constraints="{1 if f == "Class" else 0}" notnull_strength="{2 if f == "Class" else 0}" '
                   'unique_strength="0" exp_strength="0"/>' for f in fields)
    return (renderer + f"<fieldConfiguration>{fc}</fieldConfiguration><defaults>{defaults}</defaults>"
            f"<constraints>{cons}</constraints><layerGeometryType>2</layerGeometryType>")


def _covered_style(labeler, fields):
    """The covered layer: a dashed outline, and a form that fills in who and when by itself."""
    who = ANYONE_EXPR if labeler is None else "'" + str(labeler).replace("'", "''") + "'"
    expr = dict(labeler=who, drawn="now()")
    hidden = '<editWidget type="Hidden"><config><Option/></config></editWidget>'
    plain = '<editWidget type="TextEdit"><config><Option/></config></editWidget>'
    fc = "".join(f'<field name="{f}">{plain if f == "note" else hidden}</field>' for f in fields)
    defaults = "".join(f'<default field="{f}" expression="{_x(expr.get(f, ""))}" applyOnUpdate="0"/>' for f in fields)
    return (_outline_style(COVERED_COLOR, width=1.0, line_style="dash", fill=COVERED_COLOR + ",28", fill_style="solid")
            .replace("<layerGeometryType>2</layerGeometryType>", "")
            + f"<fieldConfiguration>{fc}</fieldConfiguration><defaults>{defaults}</defaults><layerGeometryType>2</layerGeometryType>")


def _outline_style(rgb, width=0.8, line_style="solid", fill="0,0,0,0", fill_style="no"):
    return ('<renderer-v2 type="singleSymbol" forceraster="0" symbollevels="0" enableorderby="0" referencescale="-1"><symbols>'
            + _fill_symbol(0, fill, f"{rgb},255", width, fill_style=fill_style, line_style=line_style)
            + "</symbols></renderer-v2><layerGeometryType>2</layerGeometryType>")


def _qml(inner):
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
            f'<qgis version="{QGIS_VERSION}" styleCategories="Symbology|Forms|Fields">{inner}</qgis>\n')


def _crs_xml(crs):
    """<spatialrefsys> for a rasterio CRS."""
    from pyproj import CRS
    c = CRS.from_wkt(crs.to_wkt())
    auth = c.to_authority()
    authid = f"{auth[0]}:{auth[1]}" if auth else ""
    srid = auth[1] if auth and auth[0] == "EPSG" else "0"
    return (f'<spatialrefsys nativeFormat="Wkt"><wkt>{_x(c.to_wkt())}</wkt><proj4>{_x(c.to_proj4())}</proj4>'
            f"<srid>{srid}</srid><authid>{authid}</authid><description>{_x(c.name)}</description>"
            f"<geographicflag>{'true' if c.is_geographic else 'false'}</geographicflag></spatialrefsys>")


def _raster_layer(lid, title, source, n_color):
    """A display-ready 8-bit raster: no stretch, the mask shown as transparency."""
    ce = "<minValue>0</minValue><maxValue>255</maxValue><algorithm>NoEnhancement</algorithm>"
    if n_color == 3:
        rend = (f'<rasterrenderer type="multibandcolor" redBand="1" greenBand="2" blueBand="3" alphaBand="4" opacity="1" nodataColor="">'
                f"<rasterTransparency/><redContrastEnhancement>{ce}</redContrastEnhancement><greenContrastEnhancement>{ce}"
                f"</greenContrastEnhancement><blueContrastEnhancement>{ce}</blueContrastEnhancement></rasterrenderer>")
    else:
        rend = ('<rasterrenderer type="singlebandgray" grayBand="1" gradient="BlackToWhite" alphaBand="2" opacity="1" nodataColor="">'
                f"<rasterTransparency/><contrastEnhancement>{ce}</contrastEnhancement></rasterrenderer>")
    return (f'<maplayer type="raster" hasScaleBasedVisibilityFlag="0" styleCategories="AllStyleCategories"><id>{lid}</id>'
            f"<datasource>{_x(source)}</datasource><layername>{_x(title)}</layername><provider>gdal</provider>"
            f'<pipe><provider><resampling enabled="false" maxOversampling="2" zoomedInResamplingMethod="nearestNeighbour" '
            f'zoomedOutResamplingMethod="nearestNeighbour"/></provider>{rend}<brightnesscontrast brightness="0" contrast="0" gamma="1"/>'
            '<huesaturation saturation="0" grayscaleMode="0" colorizeOn="0" invertColors="0"/><rasterresampler maxOversampling="2"/>'
            "<resamplingStage>resamplingFilter</resamplingStage></pipe><blendMode>0</blendMode></maplayer>")


def _vector_layer(lid, title, source, inner, read_only):
    return (f'<maplayer type="vector" geometry="Polygon" wkbType="MultiPolygon" readOnly="{1 if read_only else 0}" '
            f'hasScaleBasedVisibilityFlag="0" labelsEnabled="0" styleCategories="AllStyleCategories"><id>{lid}</id>'
            f"<datasource>{_x(source)}</datasource><layername>{_x(title)}</layername>"
            f'<provider encoding="UTF-8">ogr</provider>{inner}<blendMode>0</blendMode><featureBlendMode>0</featureBlendMode>'
            "<layerOpacity>1</layerOpacity></maplayer>")


def write_project(path, title, crs, layers, extent):
    """Write a QGIS project. layers run top to bottom; each is dict(id, title, source, kind, visible, xml)."""
    srs = _crs_xml(crs)
    tree = "".join(
        f'<layer-tree-layer id="{l["id"]}" name="{_x(l["title"])}" source="{_x(l["source"])}" providerKey="{l["provider"]}" '
        f'checked="{"Qt::Checked" if l["visible"] else "Qt::Unchecked"}" expanded="{1 if l["id"].startswith("vector_labels") else 0}">'
        "<customproperties/></layer-tree-layer>" for l in layers)
    order = "".join(f"<item>{l['id']}</item>" for l in layers)
    x0, y0, x1, y1 = extent
    doc = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis projectname="{_x(title)}" version="{QGIS_VERSION}">
<title>{_x(title)}</title>
<projectCrs>{srs}</projectCrs>
<layer-tree-group><customproperties/>{tree}<custom-order enabled="0">{order}</custom-order></layer-tree-group>
<snapping-settings enabled="1" mode="2" type="3" tolerance="10" unit="1" intersection-snapping="0" self-snapping="0" scaleDependencyMode="0" minScale="0" maxScale="0"><individual-layer-settings/></snapping-settings>
<mapcanvas name="theMapCanvas" annotationsVisible="1"><units>meters</units><extent><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></extent><rotation>0</rotation><destinationsrs>{srs}</destinationsrs><rendermaptile>0</rendermaptile></mapcanvas>
<projectlayers>{"".join(l["xml"] for l in layers)}</projectlayers>
<layerorder>{"".join(f'<layer id="{l["id"]}"/>' for l in layers)}</layerorder>
<properties>
<Digitizing><AvoidIntersectionsMode type="int">0</AvoidIntersectionsMode><TopologicalEditing type="int">0</TopologicalEditing></Digitizing>
<Paths><Absolute type="bool">false</Absolute></Paths>
<SpatialRefSys><ProjectionsEnabled type="int">1</ProjectionsEnabled></SpatialRefSys>
<Measurement><DistanceUnits type="QString">meters</DistanceUnits><AreaUnits type="QString">m2</AreaUnits></Measurement>
<Gui><CanvasColorRedPart type="int">60</CanvasColorRedPart><CanvasColorGreenPart type="int">60</CanvasColorGreenPart><CanvasColorBluePart type="int">60</CanvasColorBluePart></Gui>
</properties>
</qgis>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


# ----------------------------------------------------------------------------------------------------------
# label file
# ----------------------------------------------------------------------------------------------------------
LABEL_FIELDS = [("Class", ogr.OFTInteger, 0), ("subtype", ogr.OFTString, 80), ("note", ogr.OFTString, 200),
                ("labeler", ogr.OFTString, 60), ("drawn", ogr.OFTDateTime, 0)]
COVERED_FIELDS = [("note", ogr.OFTString, 200), ("labeler", ogr.OFTString, 60), ("drawn", ogr.OFTDateTime, 0)]


def make_label_gpkg(path, labeler, crs, pieces, overlaps, excluded, calibration, classes, palette):
    """The labeler's GeoPackage: empty "labels" and "covered" layers, their outlines, and a default QGIS style
    per layer. labeler=None makes a file anyone can use: QGIS writes the computer user's name on each polygon.

    Returns {layer name: style XML} so the project can carry the same styling.
    """
    if os.path.exists(path):
        os.remove(path)
    extra = {"my_regions": (pieces, REGION_COLOR, dict(width=0.9)),
             "shared_with_neighbors": (overlaps, OVERLAP_COLOR, dict(width=0.5, line_style="dash", fill=OVERLAP_COLOR + ",40", fill_style="solid")),
             "not_labeled": (excluded, EXCLUDED_COLOR, dict(width=0.5, fill=EXCLUDED_COLOR + ",255", fill_style="b_diagonal")),
             "calibration_area": (calibration, CALIBRATION_COLOR, dict(width=0.9, line_style="dash"))}
    styles = {}
    for layer, (gdf, rgb, kw) in extra.items():
        if gdf is None or len(gdf) == 0:
            continue
        g = gdf.copy()
        g["geometry"] = [geom if geom.geom_type == "MultiPolygon" else unary_union([geom]) for geom in g.geometry]
        g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        g.to_file(path, layer=layer, driver="GPKG", geometry_type="MultiPolygon")
        styles[layer] = _outline_style(rgb, **kw)

    srs = osr.SpatialReference()
    srs.ImportFromWkt(crs.to_wkt())
    ds = ogr.GetDriverByName("GPKG").Open(path, 1) if os.path.exists(path) else ogr.GetDriverByName("GPKG").CreateDataSource(path)
    lyr = ds.CreateLayer("labels", srs, ogr.wkbMultiPolygon)
    for fname, ftype, width in LABEL_FIELDS:
        fd = ogr.FieldDefn(fname, ftype)
        if width:
            fd.SetWidth(width)
        lyr.CreateField(fd)
    cov = ds.CreateLayer("covered", srs, ogr.wkbMultiPolygon)
    for fname, ftype, width in COVERED_FIELDS:
        fd = ogr.FieldDefn(fname, ftype)
        if width:
            fd.SetWidth(width)
        cov.CreateField(fd)
    ds = None
    styles["labels"] = _labels_style(classes, palette, labeler, ["fid"] + [f[0] for f in LABEL_FIELDS])
    styles["covered"] = _covered_style(labeler, ["fid"] + [f[0] for f in COVERED_FIELDS])

    # default styles inside the GeoPackage, in the table QGIS itself uses: a layer dragged into any project
    # then arrives with its colors and its class dropdown
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE IF NOT EXISTS "layer_styles" ("id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, '
                '"f_table_catalog" TEXT(256), "f_table_schema" TEXT(256), "f_table_name" TEXT(256), '
                '"f_geometry_column" TEXT(256), "styleName" TEXT(30), "styleQML" TEXT, "styleSLD" TEXT, '
                '"useAsDefault" BOOLEAN, "description" TEXT, "owner" TEXT(30), "ui" TEXT(30), '
                "\"update_time\" DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))")
    con.execute("INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier) VALUES ('layer_styles', 'attributes', 'layer_styles')")
    for layer, inner in styles.items():
        geomcol = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?", (layer,)).fetchone()[0]
        con.execute('INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, styleName, '
                    "styleQML, styleSLD, useAsDefault, description, owner) VALUES ('', '', ?, ?, ?, ?, '', 1, 'default', '')",
                    (layer, geomcol, layer, _qml(inner)))
    con.commit()
    con.close()
    return styles


# ----------------------------------------------------------------------------------------------------------
# guide
# ----------------------------------------------------------------------------------------------------------
def write_guide(path, labeler, flight, classes, palette, pieces, has, class_notes=None, contact=""):
    """A one-page HTML guide. has: set of optional layers present ("overlaps", "excluded", "calibration", views)."""
    class_notes = class_notes or {}
    order = sorted(classes, key=lambda n: -classes[n])
    rows = "".join(f'<tr><td><span class="sw" style="background:rgb({palette[n]})"></span></td><td><b>{_x(n)}</b></td>'
                   f"<td>{_x(class_notes.get(n, ''))}</td></tr>" for n in classes)
    plist = "".join(f"<li>{_x(p)}</li>" for p in pieces)
    extra = ""
    if "calibration" in has:
        extra += ("<li><b>Start with the calibration area</b> (white dashed outline). Everyone labels that same area first, "
                  "and the team compares results before anyone goes on.</li>")
    if "overlaps" in has:
        extra += ("<li><b>Label the blue bands as well.</b> You share them with a neighbor, who labels them too. "
                  "Do not coordinate; label what you see.</li>")
    if "excluded" in has:
        extra += "<li><b>The red hatched area is left out.</b> Draw nothing there unless you were asked to collect negatives.</li>"
    views = [VIEW_TITLES[v] for v in ("rgb", "cir", "pan") if v in has]
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>How to label: {_x(labeler)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:46em;margin:2em auto;padding:0 1em;color:#222}}
h1{{font-size:1.5em}}h2{{font-size:1.15em;margin-top:1.6em}}code{{background:#eee;padding:.1em .3em;border-radius:3px}}
td{{padding:.25em .6em;vertical-align:top}}.sw{{display:inline-block;width:1.4em;height:1.1em;border:1px solid #444}}</style></head><body>
<h1>Labeling package for {_x(labeler)}</h1>
<p>Flight {_x(flight)}. Made {datetime.date.today().isoformat()}.</p>
<h2>Set up</h2>
<ol><li>Copy this whole folder to your own computer. Do not work on it inside a shared or synced drive.</li>
<li>Install QGIS 3.28 or newer if you do not have it (qgis.org, free).</li>
<li>Open <code>{slug(labeler)}_labeling.qgs</code>. The imagery, your regions and your label layer load by themselves.</li></ol>
<h2>What you see</h2>
<ul><li><b>labels</b> is your layer. It is the only one you edit.</li>
<li><b>my regions</b> (yellow outline) is the part of the marsh you label:<ul>{plist}</ul></li>
<li>The imagery views are {_x(", ".join(views))}. Tick or untick them in the Layers panel to switch.</li></ul>
<h2>Drawing a label</h2>
<ol><li>Click <b>labels</b> in the Layers panel, then the pencil button (Toggle Editing).</li>
<li>Click Add Polygon Feature. Left-click around the feature, right-click to finish.</li>
<li>Pick the class from the dropdown and press OK. The polygon takes the class color.</li>
<li>Save often with Save Layer Edits (the pencil with a disk).</li></ol>
<p>To change a class later, select the polygon with Identify Features and edit it. To move a corner, use the Vertex Tool.</p>
<h2>Rules</h2>
<ul><li><b>Polygons may overlap.</b> Where two overlap, the class later in this list wins:
{_x(", ".join(reversed(order)))}. So you can draw one large polygon for the common class and draw the damaged
features on top of it.</li>
<li><b>Label only inside your regions.</b></li>{extra}
<li>Use <b>note</b> for anything you are unsure about. <b>subtype</b> is optional.</li></ul>
<h2>Classes</h2>
<table>{rows}</table>
<h2>Sending your work back</h2>
<p>Save your edits, close QGIS, and send back one file: <code>labels_{slug(labeler)}.gpkg</code>. The imagery does not need to come back.{(" " + _x(contact)) if contact else ""}</p>
</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


# ----------------------------------------------------------------------------------------------------------
# the package
# ----------------------------------------------------------------------------------------------------------
TITLES = {"labels": "labels (draw here)", "covered": "covered (outline what you looked over)", "my_regions": "my regions",
          "shared_with_neighbors": "shared with a neighbor", "not_labeled": "not labeled", "calibration_area": "calibration area"}
def build_packages(blocks, reg, out_dir, work_dir, flight, classes, palette, views=("rgb", "pan"), margin_m=5.0,
                   full_access=(), class_notes=None, contact="", overwrite=False):
    """Build one package per labeler under out_dir. Returns a record for the manifest.

    blocks      : manifest["outputs"]["blocks"]
    reg         : from read_regions() or even_regions()
    classes     : {class name: code written to the label file}, e.g. marsh_utils.CLASSES
    palette     : {class name: "r,g,b"}
    full_access : labelers who get every block whole (for example whoever collects negatives)
    Existing imagery crops are kept unless overwrite=True; label files are never overwritten once they hold
    polygons.
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/returned", exist_ok=True)
    with rasterio.open(blocks[0]["labeling_rgb"]) as s:
        crs = s.crs
    regions = reg["regions"].set_crs(crs) if reg["regions"].crs is None else reg["regions"].to_crs(crs)
    boxes = block_boxes(blocks)
    names = list(dict.fromkeys(list(regions.labeler) + list(full_access)))
    overlaps = find_overlaps(regions)
    excluded, calibration = (None if reg.get(k) is None else reg[k].to_crs(crs) for k in ("excluded", "calibration"))
    cal_geom = None if calibration is None else unary_union(list(calibration.geometry))
    src_views = block_views(blocks, work_dir, views=views)

    # the regions as built, with real names, for the record and for the merge step
    rec_file = f"{out_dir}/labeling_regions_used.gpkg"
    if os.path.exists(rec_file):
        os.remove(rec_file)
    regions.to_file(rec_file, layer="regions", driver="GPKG")
    if len(overlaps):
        overlaps.to_file(rec_file, layer="overlaps", driver="GPKG")
    for k, g in (("excluded", excluded), ("calibration", calibration)):
        if g is not None:
            g.to_file(rec_file, layer=k, driver="GPKG")

    record = {}
    for name in names:
        sl = slug(name)
        folder = f"{out_dir}/{sl}"
        os.makedirs(f"{folder}/imagery", exist_ok=True)
        mine = regions[regions.labeler == name]
        whole = name in full_access
        if whole:
            geom = unary_union(list(boxes.values()))
            pieces = gpd.GeoDataFrame([dict(labeler=name, piece="the whole flight", geometry=geom)], crs=crs)
        else:
            geom = unary_union(list(mine.geometry))
            pieces = mine
        area = geom if cal_geom is None else unary_union([geom, cal_geom])
        my_overlaps = overlaps[[name in s.split(" + ") for s in overlaps.labelers]] if len(overlaps) and not whole else None
        my_excluded = None if excluded is None or not excluded.intersects(area.buffer(margin_m)).any() else excluded

        # imagery
        layers_img, mb = [], 0.0
        for bid, bx in boxes.items():
            if area.intersection(bx).area < 1.0:
                continue
            for view in views:
                src = src_views[bid][view]
                dst = f"{folder}/imagery/block{bid}_{view}.tif"
                if overwrite or not os.path.exists(dst):
                    if whole:
                        shutil.copy(src, dst)
                    elif crop_view(src, dst, area.intersection(bx.buffer(margin_m)), margin_m=margin_m) is None:
                        continue
                mb += os.path.getsize(dst) / 1e6
                lid = f"imagery_block{bid}_{view}_{sl}"                # QGIS discards ids of 10 characters or fewer
                layers_img.append(dict(id=lid, view=view, title=f"block {bid} {VIEW_TITLES[view]}", provider="gdal",
                                       source=f"./imagery/block{bid}_{view}.tif", visible=(view == views[0]),
                                       xml=_raster_layer(lid, f"block {bid} {VIEW_TITLES[view]}",
                                                         f"./imagery/block{bid}_{view}.tif", 1 if view == "pan" else 3)))
        if not layers_img:
            print(f"{name}: regions do not touch any block; skipped")
            continue

        # label file (kept if it already holds polygons)
        gpkg = f"{folder}/labels_{sl}.gpkg"
        n_existing = 0
        if os.path.exists(gpkg):
            try:
                n_existing = len(gpd.read_file(gpkg, layer="labels"))
            except Exception:
                n_existing = 0
        if n_existing:
            print(f"{name}: label file already holds {n_existing} polygons; left untouched")
            styles = None
        else:
            styles = make_label_gpkg(gpkg, name, crs, pieces[["piece", "geometry"]], my_overlaps, my_excluded,
                                     calibration, classes, palette)

        # project
        if styles is not None:
            titles = dict(TITLES)
            vec = [dict(id=f"vector_{k}_{sl}", title=titles[k], provider="ogr", source=f"./labels_{sl}.gpkg|layername={k}",
                        visible=True, xml=_vector_layer(f"vector_{k}_{sl}", titles[k], f"./labels_{sl}.gpkg|layername={k}",
                                                        styles[k], read_only=(k not in ("labels", "covered"))))
                   for k in ("labels", "covered", "calibration_area", "my_regions", "shared_with_neighbors", "not_labeled") if k in styles]
            by_view = sorted(layers_img, key=lambda l: list(views).index(l["view"]))
            x0, y0, x1, y1 = area.bounds
            pad = 0.03 * max(x1 - x0, y1 - y0)
            write_project(f"{folder}/{sl}_labeling.qgs", f"Crab labeling: {name} ({flight})", crs, vec + by_view,
                          (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
            has = set(views) | ({"overlaps"} if "shared_with_neighbors" in styles else set()) \
                | ({"excluded"} if "not_labeled" in styles else set()) | ({"calibration"} if "calibration_area" in styles else set())
            write_guide(f"{folder}/HOW_TO_LABEL.html", name, flight, classes, palette, list(pieces.piece), has,
                        class_notes=class_notes, contact=contact)
        ha = geom.intersection(unary_union(list(boxes.values()))).area / 1e4
        record[name] = dict(folder=folder, project=f"{folder}/{sl}_labeling.qgs", label_file=gpkg,
                            return_as=f"{out_dir}/returned/labels_{sl}.gpkg", pieces=list(map(str, pieces.piece)),
                            imagery_ha=round(ha, 2), imagery_mb=round(mb), whole_flight=whole)
        print(f"{name}: {len(layers_img)} imagery files, {mb:.0f} MB, {ha:.2f} ha -> {folder}")
    return dict(package_dir=out_dir, regions_file=rec_file, returned_dir=f"{out_dir}/returned",
                label_dir=os.path.dirname(out_dir.rstrip("/")), views=list(views), assign="regions",
                classes=dict(classes), labelers=record, overlap_bands=int(len(overlaps)),
                built=datetime.datetime.now().isoformat(timespec="seconds"))



def write_shared_guide(path, flight, classes, palette, names, views, class_notes=None, contact=""):
    """The one-page guide for the package everyone shares."""
    class_notes = class_notes or {}
    order = sorted(classes, key=classes.get)
    rows = "".join(f'<tr><td><span class="sw" style="background:rgb({palette[n]})"></span></td><td><b>{_x(n)}</b></td>'
                   f"<td>{_x(class_notes.get(n, ''))}</td></tr>" for n in classes)
    mine = ("<li>If a project file carries your name, open that one: " + ", ".join(f"<code>{slug(n)}_labeling.qgs</code>" for n in names)
            + ". Otherwise open <code>labeling.qgs</code>.</li>") if names else "<li>Open <code>labeling.qgs</code>.</li>"
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>How to label</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:46em;margin:2em auto;padding:0 1em;color:#222}}
h1{{font-size:1.5em}}h2{{font-size:1.15em;margin-top:1.6em}}code{{background:#eee;padding:.1em .3em;border-radius:3px}}
td{{padding:.25em .6em;vertical-align:top}}.sw{{display:inline-block;width:1.4em;height:1.1em;border:1px solid #444}}</style></head><body>
<h1>Labeling crab damage</h1>
<p>Flight {_x(flight)}. Made {datetime.date.today().isoformat()}.</p>
<h2>Set up</h2>
<ol><li>Copy this whole folder to your own computer. Do not work on it inside a shared or synced drive.</li>
<li>Install QGIS 3.28 or newer if you do not have it (qgis.org, free).</li>
{mine}
<li>The imagery and your label layer load by themselves. The imagery views are {_x(", ".join(VIEW_TITLES[v] for v in views))};
tick or untick them in the Layers panel to switch.</li></ol>
<h2>What to label</h2>
<p>Label damage and banks <b>wherever you see them</b>. You do not need to cover the whole marsh, and you do not
need to label undamaged ground. A few well-drawn examples of each kind are worth more than many rough ones.</p>
<h2>Drawing a label</h2>
<ol><li>Click <b>labels</b> in the Layers panel, then the pencil button (Toggle Editing).</li>
<li>Click Add Polygon Feature. Left-click around the feature, right-click to finish.</li>
<li>Pick the class from the dropdown and press OK. The polygon takes the class color.</li>
<li>Save often with Save Layer Edits (the pencil with a disk).</li></ol>
<p><b>If none of the classes fits,</b> leave the class empty and type your own name for it in <b>subtype</b>.
QGIS will warn that the class is empty; that is fine. You can also use subtype to split a class more finely,
and <b>note</b> for anything you are unsure about.</p>
<p>Polygons may overlap. Where two overlap, the class later in this list wins: {_x(", ".join(order))}.</p>
<h2>Classes</h2>
<table>{rows}</table>
<h2>For team members adding negatives</h2>
<p>The layer <b>covered</b> is for marking ground that has been looked over completely. Draw one rough outline
around such an area. Everything inside it that nobody labeled then counts as <b>other</b>. An outline never
overrides a label, so it is safe to draw one around an expert's work.</p>
<h2>Sending your work back</h2>
<p>Save your edits, close QGIS, and send back one file: your <code>labels_....gpkg</code>. If it is called
<code>labels_{ANYONE}.gpkg</code>, please put your name in place of {ANYONE} first. The imagery does not need to
come back.{(" " + _x(contact)) if contact else ""}</p>
</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def build_shared_package(blocks, out_dir, work_dir, flight, classes, palette, names=(), only_blocks=None,
                         views=("rgb", "pan"), class_notes=None, contact="", overwrite=False):
    """Build one package that everyone uses: the whole flight, imagery stored once.

    The folder out_dir/everyone holds the imagery, a label file and project anyone can use
    (labels_YOURNAME.gpkg, labeling.qgs), and a label file and project for each person in names. Nobody is
    assigned an area. only_blocks, {name: [block ids]}, limits what a named person's project shows.
    Existing imagery is kept unless overwrite=True; a label file that holds polygons is never replaced.
    Returns a record for the manifest.
    """
    only_blocks = only_blocks or {}
    folder = f"{out_dir}/everyone"
    os.makedirs(f"{folder}/imagery", exist_ok=True)
    os.makedirs(f"{out_dir}/returned", exist_ok=True)
    with rasterio.open(blocks[0]["labeling_rgb"]) as s:
        crs = s.crs
    boxes = block_boxes(blocks)
    src_views = block_views(blocks, work_dir, views=views)
    mb = 0.0
    for bid in boxes:
        for view in views:
            dst = f"{folder}/imagery/block{bid}_{view}.tif"
            if overwrite or not os.path.exists(dst):
                shutil.copy(src_views[bid][view], dst)
            mb += os.path.getsize(dst) / 1e6
    print(f"imagery: {len(boxes) * len(views)} files, {mb:.0f} MB -> {folder}/imagery")

    def one(name):
        """Label file and project for one person (name=None: the pair anyone can use)."""
        sl = ANYONE if name is None else slug(name)
        mine = [b for b in boxes if name is None or str(b) in map(str, only_blocks.get(name, boxes))]
        unknown = [] if name is None else [b for b in map(str, only_blocks.get(name, [])) if b not in boxes]
        if unknown or not mine:
            raise ValueError(f"{name}: only_blocks names block(s) {unknown or only_blocks.get(name)}; the flight has {list(boxes)}")
        area = gpd.GeoDataFrame([dict(piece=f"block {b}", geometry=boxes[b]) for b in mine], crs=crs)
        gpkg = f"{folder}/labels_{sl}.gpkg"
        project = f"{folder}/labeling.qgs" if name is None else f"{folder}/{sl}_labeling.qgs"
        held = 0
        if os.path.exists(gpkg):
            try:
                held = len(gpd.read_file(gpkg, layer="labels")) + len(gpd.read_file(gpkg, layer="covered"))
            except Exception:
                held = 0
        if held:
            print(f"{name or 'anyone'}: label file already holds {held} polygons; left untouched")
        else:
            styles = make_label_gpkg(gpkg, name, crs, area, None, None, None, classes, palette)
            titles = dict(TITLES, my_regions="flight area")
            layers = [dict(id=f"vector_{k}_{sl}", title=titles[k], provider="ogr", source=f"./labels_{sl}.gpkg|layername={k}",
                           visible=True, xml=_vector_layer(f"vector_{k}_{sl}", titles[k], f"./labels_{sl}.gpkg|layername={k}",
                                                           styles[k], read_only=(k not in ("labels", "covered"))))
                      for k in ("labels", "covered", "my_regions")]
            for view in views:
                for b in mine:
                    lid, title, src = f"imagery_block{b}_{view}_{sl}", f"block {b} {VIEW_TITLES[view]}", f"./imagery/block{b}_{view}.tif"
                    layers.append(dict(id=lid, title=title, provider="gdal", source=src, visible=(view == views[0]),
                                       xml=_raster_layer(lid, title, src, 1 if view == "pan" else 3)))
            x0, y0, x1, y1 = unary_union([boxes[b] for b in mine]).bounds
            pad = 0.03 * max(x1 - x0, y1 - y0)
            write_project(project, f"Crab labeling ({flight})" + (f": {name}" if name else ""), crs, layers,
                          (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        return dict(folder=folder, project=project, label_file=gpkg, return_as=f"{out_dir}/returned/labels_{sl}.gpkg",
                    pieces=[f"block {b}" for b in mine], imagery_ha=round(sum(boxes[b].area for b in mine) / 1e4, 2),
                    imagery_mb=round(mb), whole_flight=True)

    anyone = one(None)
    people = {n: one(n) for n in names}
    write_shared_guide(f"{folder}/HOW_TO_LABEL.html", flight, classes, palette, list(names), views, class_notes, contact)
    print(f"label files and projects: one for anyone" + (f", and one each for {', '.join(names)}" if names else ""))
    return dict(package_dir=out_dir, shared_folder=folder, regions_file=None, returned_dir=f"{out_dir}/returned",
                label_dir=os.path.dirname(out_dir.rstrip("/")), views=list(views), classes=dict(classes), assign="everyone",
                labelers=people, anyone=anyone, overlap_bands=0, built=datetime.datetime.now().isoformat(timespec="seconds"))

def check_packages(record):
    """Open what was built and confirm each package is complete. Returns a table; raises on a broken package."""
    import pandas as pd
    import pyogrio
    rows, problems = [], []
    everyone = list(record["labelers"].items()) + ([("(anyone)", record["anyone"])] if record.get("anyone") else [])
    for name, r in everyone:
        folder = r["folder"]
        with open(r["project"], encoding="utf-8") as f:
            doc = f.read()
        sources = sorted(set(re.findall(r"<datasource>(.*?)</datasource>", doc)))
        missing = [s_ for s_ in sources if not os.path.exists(os.path.join(folder, html.unescape(s_).split("|")[0]))]
        layers = [str(l[0]) for l in pyogrio.list_layers(r["label_file"])]
        info = pyogrio.read_info(r["label_file"], layer="labels")
        fields = list(info["fields"])
        if missing:
            problems.append(f"{name}: project points at missing files {missing}")
        if "labels" not in layers or "covered" not in layers or "my_regions" not in layers or "Class" not in fields:
            problems.append(f"{name}: label file is incomplete (layers {layers}, fields {fields})")
        if not os.path.exists(f"{folder}/HOW_TO_LABEL.html"):
            problems.append(f"{name}: guide is missing")
        rows.append(dict(labeler=name, folder=os.path.basename(folder), imagery_files=sum(".tif" in s_ for s_ in sources),
                         size_mb=r["imagery_mb"], hectares=r["imagery_ha"], polygons_so_far=info["features"],
                         extra_layers=", ".join(l for l in layers if l not in ("labels", "covered", "my_regions", "layer_styles"))))
    if problems:
        raise RuntimeError("packages are not complete:\n  " + "\n  ".join(problems))
    return pd.DataFrame(rows)
