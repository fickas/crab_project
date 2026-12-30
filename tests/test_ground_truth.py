"""Tests for ground_truth.py on made-up label files. Run from the repository: python tests/test_ground_truth.py"""
import os
import sys
import tempfile
import zipfile

import geopandas as gpd
import shapely
from shapely import box

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ground_truth as gt

CRS = "EPSG:6491"
CLASSES = dict(other=1, healthy_bank=2, eroding_non_crab=3, crab_edge=4, crab_platform=5, collapsed=6)
X, Y = 330000.0, 850000.0
b = lambda x0, y0, x1, y1: box(X + x0, Y + y0, X + x1, Y + y1)
FOOT = b(0, 0, 200, 200)


def frame(rows, field, crs=CRS):
    return gpd.GeoDataFrame({field: [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=CRS).to_crs(crs)


def make(d):
    """Four people, four formats. Ann and Bob overlap on x 45 to 55, Bob and Cat on x 95 to 105."""
    # Ann: package GeoPackage (codes), a platform on top of a big healthy polygon, one with no class, one off the imagery
    ann = frame([(2, b(0, 0, 55, 20)), (5, b(10, 5, 15, 10)), (4, b(45, 40, 55, 50)), (None, b(1, 60, 2, 61)), (1, b(900, 900, 901, 901))], "Class")
    ann.to_file(f"{d}/labels_Ann.gpkg", layer="labels", driver="GPKG")
    frame([(1, b(0, 0, 55, 200))], "piece").to_file(f"{d}/labels_Ann.gpkg", layer="my_regions", driver="GPKG")
    # Bob: zipped shapefile in latitude and longitude, model ids, one self-crossing polygon
    bow = shapely.Polygon([(X + 70, Y + 70), (X + 74, Y + 74), (X + 74, Y + 70), (X + 70, Y + 74)])
    bob = frame([(1, b(45, 0, 105, 20.06)), (1, b(45, 40, 55, 50)), (0, b(60, 100, 70, 110)), (5, bow)], "class_id", "EPSG:4326")
    os.makedirs(f"{d}/t")
    bob.to_file(f"{d}/t/bobs.shp")
    with zipfile.ZipFile(f"{d}/labels_Bob.zip", "w") as z:
        for f in os.listdir(f"{d}/t"):
            z.write(f"{d}/t/{f}", f)
            os.remove(f"{d}/t/{f}")
    os.rmdir(f"{d}/t")
    # Cat: GeoJSON, class names spelled her own way; Dee: KML
    frame([("Healthy Bank", b(95, 0, 150, 20)), ("crab-edge", b(120, 40, 130, 45))], "label", "EPSG:4326").to_file(f"{d}/Cat final.geojson", driver="GeoJSON")
    frame([("collapsed", b(160, 40, 170, 45)), ("eroding_non_crab", b(180, 40, 190, 45))], "Name", "EPSG:4326").to_file(f"{d}/labels_Dee.kml", driver="KML")


def near(a, want, tol, what):
    assert abs(a - want) <= tol, f"{what}: got {a}, expected {want}"


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), f"expected {text!r} in: {e}"
        return
    raise AssertionError(f"no error; expected {text!r}")


def main():
    with tempfile.TemporaryDirectory() as root:
        d, w = f"{root}/returned", f"{root}/work"
        os.makedirs(d), os.makedirs(w)
        make(d)
        people = ["Ann", "Bob", "Cat", "Dee", "Eve"]
        plans = [gt.inspect_file(r, CLASSES, w) for r in gt.find_returned(d, people)]
        table = gt.files_table(plans, people)
        print(table.drop(columns="crs").to_string())
        got = {p["labeler"]: (p["class_field"], p["classes_as"], p["problem"]) for p in plans}
        assert got == {"Ann": ("Class", "codes 1-6", ""), "Bob": ("class_id", "ids 0-5", ""),
                       "Cat": ("label", "names", ""), "Dee": ("Name", "names", "")}, got
        assert table[table.labeler == "Eve"].problem.iloc[0] == "nothing returned yet"

        labels, rep = gt.read_labels(plans, CLASSES, CRS, FOOT)
        print(rep.to_string())
        r = rep.set_index("labeler")
        assert (r.loc["Ann", ["kept", "no_class", "off_imagery"]] == [3, 1, 1]).all()
        assert r.loc["Bob", "repaired"] == 1 and labels.crs.to_epsg() == 6491
        near(labels[(labels.labeler == "Bob") & (labels.class_name == "collapsed")].area.sum(), 8.0, 0.05, "repaired bow tie")

        summ, cross, disp = gt.compare(labels, CLASSES)
        print(summ.to_string())
        assert len(disp) == 1 and {disp.says_a[0], disp.says_b[0]} == {"crab_edge", "healthy_bank"}
        near(disp.area_m2[0], 100, 0.3, "disputed area")
        near(cross.loc["healthy_bank", "crab_edge"], 100, 0.3, "class table")

        none = gt.read_decisions(None, CLASSES, CRS)
        g, still = gt.build(labels, disp, none, CLASSES, "test")
        assert len(still) == 1 and not g.intersects(b(46, 41, 54, 49)).any(), "an open dispute must hold no label"
        t = gt.class_table(g, CLASSES).set_index("class_name")
        print(t.to_string())
        near(t.area_m2["crab_platform"], 25, 0.1, "platform")
        near(t.area_m2["healthy_bank"], 55 * 20 - 25 + 50 * 20.06 + 45 * 20, 3, "healthy, overlaps counted once")
        near(t.area_m2["other"], 100, 0.3, "other")

        out, rev = f"{root}/labels/gt_labeled.gpkg", f"{root}/labels/review.gpkg"
        gt.write_outputs(g, still, none, CLASSES, out, rev, w)
        back = gpd.read_file(out, layer="ground_truth")
        assert len(back) == len(g) and {"class_id", "class_name", "source"} <= set(back.columns)
        assert (back.class_id.map(dict(enumerate(CLASSES))) == back.class_name).all()

        # a reviewer decides, then everything is rerun
        q = gpd.read_file(rev, layer="disputed")
        q["decision"], q["decided_by"] = ["crab_edge"], ["Steve"]
        q.to_file(rev, layer="disputed", driver="GPKG")
        dec = gt.read_decisions(rev, CLASSES, CRS)
        g2, still2 = gt.build(labels, disp, dec, CLASSES, "test")
        assert len(still2) == 0
        won = g2[g2.method == "review"]
        assert list(won.class_name) == ["crab_edge"] and list(won.labeler) == ["Steve"]
        gt.write_outputs(g2, still2, dec, CLASSES, out, rev, w)
        assert len(gt.read_decisions(rev, CLASSES, CRS)) == 1, "decisions must survive a rerun"
        assert len(os.listdir(f"{root}/labels/previous")) == 2, "the versions replaced must be kept"
        dec["class_name"] = [gt.SKIP]
        g3, still3 = gt.build(labels, disp, dec, CLASSES, "test")
        assert len(still3) == 0 and not g3.intersects(b(46, 41, 54, 49)).any()

        # "other" drawn on top of a bank polygon loses to it, and the class table says so
        under = gpd.GeoDataFrame(dict(class_id=[1, 0], class_name=["healthy_bank", "other"]), geometry=[b(0, 0, 9, 9), b(1, 1, 2, 2)], crs=CRS)
        assert "higher class" in gt.class_table(under, CLASSES).warning[0]

        # two people drawing one line 6 cm apart is an edge, not a dispute
        two = gpd.GeoDataFrame(dict(class_id=[1, 3], labeler=["A", "B"]), geometry=[b(0, 0, 10, 10), b(9.94, 0, 20, 10)], crs=CRS)
        summ, _, disp2 = gt.compare(two, CLASSES)
        assert len(disp2) == 0 and summ.edge_pct[0] == 100

        # files that must stop the run rather than be guessed at
        amb = f"{root}/amb"
        os.makedirs(amb)
        frame([(1, b(0, 0, 1, 1)), (4, b(2, 0, 3, 1))], "Class").to_file(f"{amb}/labels_Ann.shp")
        rec = gt.find_returned(amb, people)[0]
        p = gt.inspect_file(rec, CLASSES, w)
        assert "say which" in p["problem"], p["problem"]
        raises(lambda: gt.read_labels([p], CLASSES, CRS), "say which")
        for numbers, want in (("codes", ["other", "crab_edge"]), ("ids", ["healthy_bank", "crab_platform"])):
            q = gt.inspect_file(rec, CLASSES, w, dict(numbers=numbers))
            assert list(gt.read_labels([q], CLASSES, CRS)[0].class_name) == want
        os.remove(f"{amb}/labels_Ann.prj")
        assert "coordinate system" in gt.inspect_file(rec, CLASSES, w)["problem"]
        os.remove(f"{amb}/labels_Ann.dbf")
        assert "several files" in gt.inspect_file(rec, CLASSES, w)["problem"]
        frame([("mystery", b(0, 0, 1, 1))], "Class").to_file(f"{amb}/labels_Bob.gpkg", layer="labels", driver="GPKG")
        p = gt.inspect_file(gt.find_returned(amb, people)[1], CLASSES, w)
        assert "mystery" in p["problem"], p["problem"]
        frame([(1, b(0, 0, 1, 1))], "Class").to_file(f"{amb}/labels_Bob (1).gpkg", layer="labels", driver="GPKG")
        raises(lambda: gt.find_returned(amb, people), "more than one file for Bob")
    print("ALL PASSED")


if __name__ == "__main__":
    main()
