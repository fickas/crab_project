"""Turn the label files that come back from the labelers into one ground-truth GeoPackage.

Steps, in the order 04_ground_truth runs them:

    find_returned    which files came back, and whose they are
    inspect_file     what each file is: format, layer, coordinate system, class field, names or codes
    read_labels      every file converted to one form, with bad shapes repaired and problems counted
    compare          where two people labeled the same ground: how often they agree, and where they do not
    build            the ground truth, with settled disagreements applied and open ones left out
    write_outputs    gt_labeled.gpkg for training, and review.gpkg for settling the disagreements

The result follows the contract in marsh_utils: layer "ground_truth", with class_id (0 to 5, in CLASS_NAMES
order), class_name and source. Ground nobody labeled, and ground still in dispute, has no polygon, so training
ignores it.

The class scheme is passed in ({class name: code in label files}), so marsh_utils stays its only definition.
Requires: numpy, pandas, geopandas, pyogrio, shapely.
"""
import datetime
import os
import re
import shutil
import tempfile
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.ops import unary_union

FORMATS = (".gpkg", ".shp", ".geojson", ".json", ".kml", ".kmz", ".fgb", ".gml", ".zip")
CLASS_FIELDS = ("class", "class_name", "class_id", "classid", "classname", "label", "type", "category", "name",
                "gridcode", "value", "dn", "description")
OUTLINE_LAYERS = ("my_regions", "shared_with_neighbors", "not_labeled", "calibration_area", "layer_styles",
                  "covered", "flight_area")
COVERED = "covered"         # layer of outlines: everything nobody labeled inside one counts as 'other' 
SKIP = "leave_out"          # a reviewer's decision that a disputed place stays unlabeled


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")


def _polygons(geom):
    """The polygon part of a geometry, repaired and flattened to 2D; None if nothing is left."""
    if geom is None or geom.is_empty:
        return None
    geom = shapely.force_2d(geom)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    parts = [g for g in shapely.get_parts(shapely.get_parts(geom)) if g.geom_type == "Polygon" and g.area > 0]
    return unary_union(parts) if parts else None


def _clean(geom):
    """Same, for the result of an overlay (which can leave lines and points behind)."""
    return _polygons(geom) or shapely.Polygon()


# ----------------------------------------------------------------------------------------------------------
# what came back
# ----------------------------------------------------------------------------------------------------------
def find_returned(returned_dir, labelers=(), who=None):
    """Label files in the returned folder: [{path, file, labeler}].

    labelers : the names packages were built for
    who      : {file name: labeler} for files whose name does not say
    A file belongs to the labeler whose name follows "labels_" in it. Two files for one person stop the run,
    because the older one could bring back polygons that person has since deleted.
    """
    who, by_slug, out = who or {}, {_slug(n).lower(): n for n in labelers}, []
    for f in sorted(os.listdir(returned_dir)):
        if f.startswith((".", "~")) or not f.lower().endswith(FORMATS):
            if not f.startswith(".") and f.lower().endswith((".gdb", ".tab", ".mif", ".dxf", ".csv", ".qgz", ".qgs")):
                print(f"  skipped {f}: not a label format read here; ask for a GeoPackage or shapefile")
            continue
        stem = _slug(re.sub(r"\s*\(\d+\)$", "", f.rsplit(".", 1)[0])).lower()
        bare = re.sub(r"^labels?_", "", stem)
        name = who.get(f) or by_slug.get(bare)
        if name is None:
            hits = [n for s, n in by_slug.items() if re.search(rf"(^|_){re.escape(s)}(_|$)", bare)]
            name = hits[0] if len(hits) == 1 else None
        out.append(dict(path=os.path.join(returned_dir, f), file=f, labeler=name))
    named = [r["labeler"] for r in out if r["labeler"]]
    twice = sorted({n for n in named if named.count(n) > 1})
    if twice:
        raise ValueError("more than one file for " + "; ".join(
            f"{n}: {[r['file'] for r in out if r['labeler'] == n]}" for n in twice)
            + ". Keep the newest in the folder and move the others out.")
    return out


def _local_copy(path, work_dir):
    """Copy a file (with a shapefile's or GeoPackage's companions) off Drive, unpacking .zip and .kmz."""
    base = os.path.basename(path)
    d = tempfile.mkdtemp(prefix="gt_", dir=work_dir)
    stem = path.rsplit(".", 1)[0]
    for f in os.listdir(os.path.dirname(path) or "."):
        full = os.path.join(os.path.dirname(path) or ".", f)
        if os.path.isfile(full) and (full == path or (path.lower().endswith(".shp") and full.rsplit(".", 1)[0] == stem)
                                     or full in (path + "-wal", path + "-shm")):
            shutil.copy(full, os.path.join(d, f))
    here = os.path.join(d, base)
    if base.lower().endswith((".zip", ".kmz")):
        with zipfile.ZipFile(here) as z:
            z.extractall(d)
        inside = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs
                  if f.lower().endswith(FORMATS[:-1]) and not f.startswith("._") and os.path.join(r, f) != here]
        if len(inside) != 1:
            raise ValueError(f"{base}: expected one label file inside, found {[os.path.basename(i) for i in inside]}")
        here = inside[0]
    if here.lower().endswith(".shp"):
        gone = [e for e in (".dbf", ".shx") if not any(os.path.exists(here[:-4] + v) for v in (e, e.upper()))]
        if gone:
            raise ValueError(f"{base}: a shapefile is several files and {gone} did not come back. Ask for all of them, or a zip.")
    return here


# ----------------------------------------------------------------------------------------------------------
# what each file is
# ----------------------------------------------------------------------------------------------------------
def _is_null(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT or str(v).strip().lower() in ("", "nan", "none", "null", "<na>")


def _number(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else None
    except (TypeError, ValueError, OverflowError):
        return None


def class_reader(values, classes, numbers=None, aliases=None):
    """How a column's values name classes. Returns (kind, {raw value: class name}, values not understood).

    kind is "names", "codes 1-6" (what the labeling packages write), "ids 0-5" (what the model uses) or
    "unclear": numbers that fit both. Guessing wrong there would shift every class by one, so the caller must
    say which it is with numbers="codes" or numbers="ids".
    """
    names = {_norm(n): n for n in classes}
    names.update({_norm(k): v for k, v in (aliases or {}).items()})
    ids = {i: n for i, n in enumerate(sorted(classes, key=classes.get))}
    codes = {c: n for n, c in classes.items()}
    vals = list(dict.fromkeys(v for v in values if not _is_null(v)))
    if not vals:
        return "empty", {}, []
    if all(_number(v) is not None for v in vals):
        nums = {_number(v) for v in vals}
        fits = [k for k, m in (("codes", codes), ("ids", ids)) if nums <= set(m)]
        kind = numbers or (fits[0] if len(fits) == 1 else "unclear" if fits else "codes")
        if kind == "unclear":
            return "unclear", {}, []
        m = codes if kind == "codes" else ids
        label = f"{kind} {min(m)}-{max(m)}"
        return label, {v: m[_number(v)] for v in vals if _number(v) in m}, [v for v in vals if _number(v) not in m]
    got = {v: names[_norm(v)] for v in vals if _norm(v) in names}
    return "names", got, [v for v in vals if v not in got]


def inspect_file(rec, classes, work_dir, override=None, aliases=None):
    """Work out what one returned file is. Returns rec plus format, layer, crs, class_field, classes_as, problem.

    override: {"layer":, "class_field":, "numbers": "codes" | "ids", "crs":, "labeler":, "all_are": class name}
    for anything the file does not make clear.
    """
    o = override or {}
    out = dict(rec, format="", layer="", crs="", class_field="", classes_as="", polygons=0, covered=0, problem="", _o=o)
    try:
        path = _local_copy(rec["path"], work_dir)
        out["_local"] = path
        layers = [str(l[0]) for l in pyogrio.list_layers(path)]
        for l in layers:
            if l.lower() == COVERED:
                c = gpd.read_file(path, layer=l)
                c = c[c.geometry.notna() & c.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
                if len(c) and c.crs is not None:
                    out.update(_covered=c, covered=len(c))
        cand = [o["layer"]] if o.get("layer") else [l for l in layers if l.lower() not in OUTLINE_LAYERS]
        found = []
        for l in cand:
            g = gpd.read_file(path, layer=l)
            if not isinstance(g, gpd.GeoDataFrame):
                continue
            is_poly = g.geometry.notna() & g.geometry.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])
            if not is_poly.any():
                continue
            lower = {str(c).lower(): c for c in g.columns if c != g.geometry.name}
            fields = [o["class_field"]] if o.get("class_field") else [lower[c] for c in CLASS_FIELDS if c in lower]
            best = None
            for f in fields:
                if f not in g.columns:
                    raise ValueError(f"no field {f!r}; fields are {list(lower.values())}")
                kind, got, bad = class_reader(g[f], classes, o.get("numbers"), aliases)
                score = (kind != "empty", kind == "unclear" or bool(got), -len(bad))
                if best is None or score > best[0]:
                    best = (score, f, kind, got, bad)
            found.append((l, g, best, list(lower.values())))
        out["format"] = pyogrio.read_info(path, layer=layers[0])["driver"] if layers else "?"
        if not found:
            if out.get("_covered") is not None:                # outlines only: a good file from whoever adds negatives
                c = out["_covered"]
                if out["labeler"] is None or o.get("labeler"):
                    col = next((x for x in c.columns if str(x).lower() == "labeler"), None)
                    one = [] if col is None else [v for v in c[col].unique() if not _is_null(v)]
                    out["labeler"] = o.get("labeler") or (str(one[0]) if len(one) == 1 else None)
                out.update(layer=COVERED, crs=c.crs.to_string() if c.crs.to_epsg() else c.crs.name, classes_as="outlines only")
                if out["labeler"] is None:
                    out["problem"] = "cannot tell who drew it; give it with 'labeler'"
                return out
            out["problem"] = "no polygons in it"
            return out
        pref = [x for x in found if x[0].lower() in ("labels", "ground_truth")] or \
               [x for x in found if x[2] and x[2][0][1]] or found
        if len(pref) > 1:
            out["problem"] = f"several layers could be the labels: {[x[0] for x in pref]}; name one with 'layer'"
            return out
        l, g, best, fields = pref[0]
        out.update(layer=l, polygons=len(g), _gdf=g)
        if o.get("crs"):
            g = out["_gdf"] = g.set_crs(o["crs"], allow_override=True)
        if g.crs is None:
            out["problem"] = "no coordinate system (a shapefile's .prj may be missing); give it with 'crs'"
            return out
        out["crs"] = g.crs.to_string() if g.crs.to_epsg() else g.crs.name
        if out["labeler"] is None or o.get("labeler"):
            col = next((c for c in g.columns if str(c).lower() == "labeler"), None)
            one = [] if col is None else [v for v in g[col].unique() if not _is_null(v)]
            out["labeler"] = o.get("labeler") or (str(one[0]) if len(one) == 1 else None)
            if out["labeler"] is None:
                out["problem"] = "cannot tell who drew it; give it with 'labeler'"
                return out
        if o.get("all_are"):
            if o["all_are"] not in classes:
                raise ValueError(f"all_are={o['all_are']!r} is not one of {list(classes)}")
            out.update(class_field="(none)", classes_as=f"all {o['all_are']}", _map=None)
            return out
        if best is None or best[2] == "empty":
            out["problem"] = f"no field holds the class; fields are {fields}"
            return out
        _, f, kind, got, bad = best
        if kind == "unclear" and l.lower() == "labels" and f == "Class":
            kind, got, bad = class_reader(g[f], classes, "codes", aliases)      # our own package's layer: always codes
        out.update(class_field=f, classes_as=kind, _map=got)
        if kind == "unclear":
            out["problem"] = (f"field {f!r} holds numbers that fit both codes 1-6 and ids 0-5; "
                              "say which with 'numbers': 'codes' or 'ids'")
        elif bad:
            out["problem"] = f"field {f!r} has values that are not classes: {sorted(map(str, bad))[:8]}"
    except Exception as e:
        out["problem"] = f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)
    return out


def files_table(plans, labelers=()):
    """What was found, one line per file, plus a line for everyone whose file is missing."""
    cols = ["labeler", "file", "format", "layer", "crs", "class_field", "classes_as", "polygons", "covered", "problem"]
    rows = [{c: p.get(c) for c in cols} for p in plans]
    have = {p["labeler"] for p in plans}
    rows += [dict.fromkeys(cols, "") | dict(labeler=n, problem="nothing returned yet") for n in labelers if n not in have]
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------------------------------------
# one form
# ----------------------------------------------------------------------------------------------------------
def read_labels(plans, classes, crs, footprint=None, regions=None, slack_m=1.0, aliases=None):
    """Every file's polygons in one GeoDataFrame, and a table of what had to be fixed or left out.

    crs       : the imagery's coordinate system
    footprint : the ground the imagery covers; polygons wholly outside it are left out
    regions   : GeoDataFrame with a labeler field; polygons mostly outside their labeler's region are counted, and kept
    aliases   : {a person's own wording: class name}. A polygon with no class but a subtype is placed by it;
                without an entry it is left out and its wording is listed, so nothing an expert named is lost
                silently. The subtype itself always travels with the polygon.
    """
    own_words = {_norm(k): v for k, v in (aliases or {}).items()}
    unplaced = {}
    ids = {n: i for i, n in enumerate(sorted(classes, key=classes.get))}
    stop = [f"{p['file']}: {p['problem']}" for p in plans if p["problem"]]
    if stop:
        raise ValueError("these files need an answer first (see OVERRIDES in # CONFIG):\n  " + "\n  ".join(stop))
    rows, report = [], []
    regs = None if regions is None else regions.to_crs(crs)
    for p in plans:
        if p.get("_gdf") is None:                               # a file of covered outlines only
            continue
        g = p["_gdf"].to_crs(crs)
        n = dict(labeler=p["labeler"], polygons=len(g), kept=0, repaired=0, no_class=0, own_class=0, no_shape=0,
                 off_imagery=0, duplicates=0, outside_region=0)
        mine = None if regs is None or not (regs.labeler == p["labeler"]).any() else \
            unary_union(list(regs[regs.labeler == p["labeler"]].geometry)).buffer(slack_m)
        low = {str(c).lower(): c for c in g.columns}
        raw = [None] * len(g) if p["_map"] is None else list(g[p["class_field"]])
        seen = set()
        for i, geom in enumerate(g.geometry):
            name = p["_o"]["all_are"] if p["_map"] is None else (None if _is_null(raw[i]) else p["_map"][raw[i]])
            fixed = _polygons(geom)
            if fixed is None:
                n["no_shape"] += 1
                continue
            if name is None:
                word = None if "subtype" not in low or _is_null(g[low["subtype"]].iloc[i]) else str(g[low["subtype"]].iloc[i]).strip()
                if word and _norm(word) in own_words:
                    name = own_words[_norm(word)]
                    n["own_class"] += 1
                elif word:
                    n["no_class"] += 1
                    unplaced[word] = unplaced.get(word, 0) + 1
                    continue
                else:
                    n["no_class"] += 1
                    c = fixed.representative_point()
                    print(f"  {p['labeler']}: a polygon near ({c.x:.1f}, {c.y:.1f}) has no class; left out")
                    continue
            if footprint is not None and not fixed.intersects(footprint):
                n["off_imagery"] += 1
                continue
            key = (name, shapely.normalize(fixed).wkb)
            if key in seen:
                n["duplicates"] += 1
                continue
            seen.add(key)
            n["repaired"] += not geom.is_valid
            if mine is not None and fixed.intersection(mine).area < 0.5 * fixed.area:
                n["outside_region"] += 1
            extra = {k: (None if k not in low or _is_null(g[low[k]].iloc[i]) else str(g[low[k]].iloc[i])) for k in ("subtype", "note")}
            rows.append(dict(class_id=ids[name], class_name=name, labeler=p["labeler"], file=p["file"], **extra, geometry=fixed))
            n["kept"] += 1
        report.append(n)
    if unplaced:
        print("Polygons left out because their class is the person's own wording and no class is given for it:")
        for word, k in sorted(unplaced.items(), key=lambda kv: -kv[1]):
            print(f"    {k:4d}  {word!r}")
        print("  To keep them, say which class each wording belongs to in CLASS_ALIASES, for example "
              f"{{{next(iter(unplaced))!r}: 'crab_edge'}}. The wording stays with the polygon as its subtype.")
    if not rows:
        raise ValueError("no usable polygons in any file")
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    return out, pd.DataFrame(report)


def read_covered(plans, crs, footprint=None):
    """Outlines people drew in a "covered" layer: GeoDataFrame with labeler, file, geometry (may be empty).

    A covered outline means: I looked over all of this, and whatever nobody labeled inside it is 'other'.
    """
    rows = []
    for p in plans:
        c = p.get("_covered")
        if c is None or p.get("problem"):
            continue
        for geom in c.to_crs(crs).geometry:
            fixed = _polygons(geom)
            if fixed is None:
                continue
            if footprint is not None:
                fixed = _clean(fixed.intersection(footprint))
            if fixed is not None and not fixed.is_empty and fixed.area > 0.01:
                rows.append(dict(labeler=p["labeler"], file=p["file"], geometry=fixed))
    return gpd.GeoDataFrame(rows, columns=["labeler", "file", "geometry"], geometry="geometry", crs=crs)


# ----------------------------------------------------------------------------------------------------------
# where people disagree
# ----------------------------------------------------------------------------------------------------------
def flatten(labels):
    """{class_id: geometry} for one person, with their own overlaps settled: the higher class wins."""
    out, taken = {}, shapely.Polygon()
    for c in sorted(labels.class_id.unique(), reverse=True):
        g = _clean(unary_union(list(labels[labels.class_id == c].geometry)))
        out[int(c)] = _clean(g.difference(taken))
        taken = unary_union([taken, g])
    return out


def compare(labels, classes, edge_m=0.10, min_area_m2=0.05):
    """Compare every two people wherever both put a label.

    Disagreement thinner than 2 x edge_m is two people drawing one line slightly differently. It is counted as
    "edge" and settled by class order, not sent for review. Wider disagreement becomes a disputed place.

    Returns (summary table, class-by-class area table, disputes GeoDataFrame).
    """
    names = sorted(classes, key=classes.get)
    flat = {n: flatten(g) for n, g in labels.groupby("labeler")}
    who, summary, disputes = sorted(flat), [], []
    cross = np.zeros((len(names), len(names)))
    for i, a in enumerate(who):
        for b in who[i + 1:]:
            same = edge = open_ = 0.0
            for ca, ga in flat[a].items():
                for cb, gb in flat[b].items():
                    x = _clean(ga.intersection(gb))
                    if x.is_empty:
                        continue
                    cross[min(ca, cb), max(ca, cb)] += x.area
                    if ca == cb:
                        same += x.area
                        continue
                    core = x.buffer(-edge_m, join_style="mitre").buffer(edge_m * 1.01, join_style="mitre").intersection(x)
                    keep = [q for q in shapely.get_parts(_clean(core)) if q.area >= min_area_m2] if not core.is_empty else []
                    wide = sum(q.area for q in keep)
                    open_ += wide
                    edge += x.area - wide
                    disputes += [dict(labeler_a=a, says_a=names[ca], labeler_b=b, says_b=names[cb],
                                      area_m2=round(q.area, 3), geometry=q) for q in keep]
            both = same + edge + open_
            if both > 0:
                summary.append(dict(pair=f"{a} + {b}", both_labeled_m2=round(both, 1), agree_pct=round(100 * same / both, 1),
                                    edge_pct=round(100 * edge / both, 1), disputed_pct=round(100 * open_ / both, 1)))
    cols = ["labeler_a", "says_a", "labeler_b", "says_b", "area_m2", "geometry"]
    d = gpd.GeoDataFrame(disputes, columns=cols, geometry="geometry", crs=labels.crs)
    table = pd.DataFrame(cross.round(1), index=names, columns=names)
    return (pd.DataFrame(summary, columns=["pair", "both_labeled_m2", "agree_pct", "edge_pct", "disputed_pct"]), table,
            d.sort_values("area_m2", ascending=False).reset_index(drop=True))


def read_decisions(path, classes, crs):
    """Decisions a reviewer has entered in review.gpkg: GeoDataFrame with class_name (or "leave_out")."""
    empty = gpd.GeoDataFrame(dict(class_name=[], decided_by=[], note=[]), geometry=[], crs=crs)
    if not path or not os.path.exists(path) or "disputed" not in [str(l[0]) for l in pyogrio.list_layers(path)]:
        return empty
    g = gpd.read_file(path, layer="disputed")
    g = g[[not _is_null(v) for v in g["decision"]]] if len(g) else g
    if len(g) == 0:
        return empty
    known = {_norm(n): n for n in classes} | {_norm(SKIP): SKIP}
    bad = sorted({str(v) for v in g["decision"] if _norm(v) not in known})
    if bad:
        raise ValueError(f"{os.path.basename(path)}: decisions {bad} are not classes; use {list(classes) + [SKIP]}")
    geoms = [_clean(x) for x in g.to_crs(crs).geometry]
    return gpd.GeoDataFrame(dict(class_name=[known[_norm(v)] for v in g["decision"]], decided_by=list(g["decided_by"]),
                                 note=list(g["note"])), geometry=geoms, crs=crs)


# ----------------------------------------------------------------------------------------------------------
# ground truth
# ----------------------------------------------------------------------------------------------------------
def build(labels, disputes, decisions, classes, flight, covered=None, min_covered_m2=0.25):
    """The ground truth, and the disputed places still open.

    Decided places take the reviewer's class. Open ones are cut out, so training ignores them. A decision
    holds for its ground in later runs, even when a corrected file moves the dispute a little.

    covered: outlines from read_covered(). Ground inside one that nobody labeled becomes 'other' (method
    "covered"). It gives way to every label, whoever drew it, so it never raises a dispute.
    """
    ids = {n: i for i, n in enumerate(sorted(classes, key=classes.get))}
    decided = unary_union(list(decisions.geometry)) if len(decisions) else shapely.Polygon()
    still = disputes.copy()
    if len(still) and not decided.is_empty:
        left = [_clean(g.difference(decided.buffer(0.01))) for g in still.geometry]
        still["geometry"] = left
        still = still[[g.area >= 0.05 for g in left]].copy()
        still["area_m2"] = [round(g.area, 3) for g in still.geometry]
        still = still.reset_index(drop=True)
    cut = unary_union([decided] + list(still.geometry))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    base = dict(source="team_labeled", flight=flight, superpixel_id=None, created_at=now)
    rows = []
    for r in labels.itertuples():
        g, clipped = r.geometry, False
        if not cut.is_empty and g.intersects(cut):
            g2 = _clean(g.difference(cut))
            clipped = g2.area < g.area - 1e-6
            g = g2
            if g.area < 1e-4:
                continue
        rows.append(dict(base, class_id=r.class_id, class_name=r.class_name, labeler=r.labeler, method="hand",
                         clipped=clipped, subtype=r.subtype, note=r.note, geometry=g))
    if covered is not None and len(covered):
        other = next(n for n in classes if classes[n] == min(classes.values()))
        taken = unary_union(list(labels.geometry) + [cut])
        for r in covered.itertuples():
            rest = _clean(r.geometry.difference(taken))
            for part in shapely.get_parts(rest) if not rest.is_empty else []:
                if part.area >= min_covered_m2:
                    rows.append(dict(base, class_id=ids[other], class_name=other, labeler=r.labeler, method="covered",
                                     clipped=False, subtype=None, note="unlabeled ground inside a covered outline",
                                     geometry=part))
            taken = unary_union([taken, r.geometry])              # two people's outlines over one place count once
    for r in decisions.itertuples():
        if r.class_name != SKIP and not r.geometry.is_empty:
            who = None if _is_null(r.decided_by) else str(r.decided_by)
            rows.append(dict(base, class_id=ids[r.class_name], class_name=r.class_name, labeler=who, method="review",
                             clipped=False, subtype=None, note=None if _is_null(r.note) else str(r.note), geometry=r.geometry))
    cols = ["class_id", "class_name", "source", "flight", "superpixel_id", "labeler", "method", "created_at", "clipped",
            "subtype", "note", "geometry"]
    return gpd.GeoDataFrame(rows, columns=cols, geometry="geometry", crs=labels.crs), still


def class_table(gt, classes, block_m=100.0):
    """Ground labeled per class, counting overlaps once, and how many split blocks each class reaches.

    A class found in only one or two blocks cannot appear in training, validation and test at once.
    """
    flat = flatten(gt)
    rows = []
    for i, n in enumerate(sorted(classes, key=classes.get)):
        g = flat.get(i, shapely.Polygon())
        cells = set()
        for q in shapely.get_parts(g) if not g.is_empty else []:
            x0, y0, x1, y1 = q.bounds
            for bx in range(int(x0 // block_m), int(x1 // block_m) + 1):
                for by in range(int(y0 // block_m), int(y1 // block_m) + 1):
                    if (bx, by) not in cells and q.intersects(shapely.box(bx * block_m, by * block_m, (bx + 1) * block_m, (by + 1) * block_m)):
                        cells.add((bx, by))
        n_poly = int((gt.class_id == i).sum())
        rows.append(dict(class_name=n, polygons=n_poly, area_m2=round(g.area, 1), split_blocks=len(cells),
                         warning="all of it lies under a higher class, which wins" if g.is_empty and n_poly else "no labels" if g.is_empty else "too few blocks to split three ways" if len(cells) < 3 else ""))
    return pd.DataFrame(rows)


def _review_style(classes, geom_column):
    """QGIS default style for the disputed layer, with a dropdown for the decision."""
    opts = "".join(f'<Option type="Map"><Option name="{n}" value="{n}" type="QString"/></Option>'
                   for n in sorted(classes, key=classes.get) + [SKIP])
    sym = ('<symbol name="0" type="fill" alpha="1"><layer class="SimpleFill" enabled="1" locked="0" pass="0"><Option type="Map">'
           '<Option name="color" value="255,0,255,70" type="QString"/><Option name="outline_color" value="255,0,255,255" type="QString"/>'
           '<Option name="outline_width" value="0.6" type="QString"/><Option name="style" value="solid" type="QString"/></Option></layer></symbol>')
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n<qgis version=\"3.34.0-Prizren\" "
            f'styleCategories="Symbology|Forms|Fields"><renderer-v2 type="singleSymbol"><symbols>{sym}</symbols></renderer-v2>'
            '<fieldConfiguration><field name="decision"><editWidget type="ValueMap"><config><Option type="Map">'
            f'<Option name="map" type="List">{opts}</Option></Option></config></editWidget></field></fieldConfiguration>'
            "<layerGeometryType>2</layerGeometryType></qgis>")


def _put(local, dest, keep_old):
    """Copy a finished file to Drive; the version it replaces is kept beside it with its date."""
    if keep_old and os.path.exists(dest):
        stamp = datetime.datetime.fromtimestamp(os.path.getmtime(dest)).strftime("%Y-%m-%d_%H%M%S")
        a, b = os.path.splitext(dest)
        os.makedirs(os.path.join(os.path.dirname(dest), "previous"), exist_ok=True)
        shutil.copy2(dest, os.path.join(os.path.dirname(dest), "previous", f"{os.path.basename(a)}_{stamp}{b}"))
    shutil.copy(local, dest)


def write_outputs(gt, still_open, decisions, classes, gt_path, review_path, work_dir):
    """Write gt_labeled.gpkg and review.gpkg. Earlier versions go to a "previous" folder; decisions are carried over."""
    import sqlite3
    d = tempfile.mkdtemp(prefix="gt_out_", dir=work_dir)
    os.makedirs(os.path.dirname(gt_path), exist_ok=True)
    f = os.path.join(d, "gt.gpkg")
    gt.to_file(f, layer="ground_truth", driver="GPKG")
    _put(f, gt_path, keep_old=True)

    n, m = len(still_open), len(decisions)
    blank = [None] * n
    rev = gpd.GeoDataFrame(dict(
        labeler_a=list(still_open.labeler_a) + [None] * m, says_a=list(still_open.says_a) + [None] * m,
        labeler_b=list(still_open.labeler_b) + [None] * m, says_b=list(still_open.says_b) + [None] * m,
        area_m2=list(still_open.area_m2) + [round(g.area, 3) for g in decisions.geometry],
        decision=pd.Series(blank + list(decisions.class_name), dtype="object"),
        decided_by=pd.Series(blank + [None if _is_null(v) else str(v) for v in decisions.decided_by], dtype="object"),
        note=pd.Series(blank + [None if _is_null(v) else str(v) for v in decisions.note], dtype="object")),
        geometry=[g if g.geom_type == "MultiPolygon" else shapely.MultiPolygon([g]) for g in
                  list(still_open.geometry) + list(decisions.geometry)], crs=gt.crs)
    f = os.path.join(d, "review.gpkg")
    schema = dict(geometry="MultiPolygon", properties=dict(labeler_a="str", says_a="str", labeler_b="str", says_b="str",
                                                           area_m2="float", decision="str", decided_by="str", note="str"))
    for k in schema["properties"]:
        if schema["properties"][k] == "str":
            rev[k] = rev[k].astype("object")
    rev.to_file(f, layer="disputed", driver="GPKG", geometry_type="MultiPolygon")
    con = sqlite3.connect(f)
    geom = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name='disputed'").fetchone()[0]
    con.execute('CREATE TABLE IF NOT EXISTS "layer_styles" ("id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, '
                '"f_table_catalog" TEXT(256), "f_table_schema" TEXT(256), "f_table_name" TEXT(256), "f_geometry_column" TEXT(256), '
                '"styleName" TEXT(30), "styleQML" TEXT, "styleSLD" TEXT, "useAsDefault" BOOLEAN, "description" TEXT, '
                "\"owner\" TEXT(30), \"ui\" TEXT(30), \"update_time\" DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))")
    con.execute("INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier) VALUES ('layer_styles','attributes','layer_styles')")
    con.execute("INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, styleName, styleQML, "
                "styleSLD, useAsDefault, description, owner) VALUES ('','','disputed',?,'disputed',?,'',1,'','')",
                (geom, _review_style(classes, geom)))
    con.commit()
    con.close()
    _put(f, review_path, keep_old=True)
    print(f"ground truth: {len(gt)} polygons -> {gt_path}")
    print(f"review file : {n} open, {m} decided -> {review_path}")


def plot(gt, still_open, blocks, palette, max_px=1400):
    """The ground truth over the imagery, one panel per block; open disputes in magenta."""
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.patches import Patch
    from rasterio.plot import plotting_extent
    fig, axes = plt.subplots(1, len(blocks), figsize=(11 * len(blocks), 11), squeeze=False)
    rgb = {n: tuple(int(v) / 255 for v in palette[n].split(",")) for n in palette}
    for ax, b in zip(axes[0], blocks):
        with rasterio.open(b["labeling_rgb"]) as s:
            k = max(1, max(s.width, s.height) // max_px)
            img = s.read(out_shape=(s.count, s.height // k, s.width // k))
            m = s.dataset_mask(out_shape=(s.height // k, s.width // k))
            ax.imshow(np.dstack([img[0], img[1], img[2], m]), extent=plotting_extent(s))
        for cid in sorted(gt.class_id.unique()):
            g = gt[gt.class_id == cid]
            g.plot(ax=ax, facecolor=rgb[g.class_name.iloc[0]] + (0.45,), edgecolor=rgb[g.class_name.iloc[0]], linewidth=0.8)
        if len(still_open):
            still_open.plot(ax=ax, facecolor="none", edgecolor="magenta", linewidth=1.8)
        x0, y0, x1, y1 = b["bounds"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(f"block {b['id']}")
        ax.set_axis_off()
    axes[0][0].legend(handles=[Patch(color=rgb[n], label=n) for n in palette] +
                      [Patch(fc="none", ec="magenta", label="disputed, left out")], loc="lower left")
    plt.tight_layout()
    plt.show()
