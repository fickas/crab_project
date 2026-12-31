"""Open a labeling package in real QGIS (no window) and check it is what a labeler should get.

Needs QGIS with its Python bindings; run it with the Python that QGIS uses, for example
    QT_QPA_PLATFORM=offscreen /usr/bin/python3 tests/check_qgis_package.py PACKAGE_FOLDER PROJECT.qgs [picture.png]
The folder is copied elsewhere first, as if downloaded to another computer.
"""
import os, shutil, sys, tempfile
from qgis.core import *
from qgis.gui import QgsMapCanvas
from qgis.PyQt.QtCore import QSize

src, proj = sys.argv[1], sys.argv[2]
png = sys.argv[3] if len(sys.argv) > 3 else None
moved = os.path.join(tempfile.mkdtemp(), "package")
shutil.copytree(src, moved)
app = QgsApplication([], True); app.initQgis()
p = QgsProject.instance()
canvas = QgsMapCanvas(); canvas.resize(1400, 1000)
p.readProject.connect(canvas.readProject)
fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond: fails.append(msg)
check(p.read(os.path.join(moved, proj)), f"project {proj} opens | {p.title()} | {p.crs().authid()}")
nodes = p.layerTreeRoot().findLayers(); layers = [n.layer() for n in nodes]
for n in nodes:
    l = n.layer()
    print(f"     {'[x]' if n.isVisible() else '[ ]'} {n.name():42s} {'missing' if l is None else os.path.relpath(l.source().split('|')[0], moved)}")
check(all(l is not None and l.isValid() for l in layers), "every layer loads from the moved folder")
vec = {l.source().split("layername=")[-1]: l for l in layers if l is not None and l.type() == QgsMapLayerType.VectorLayer}
lab, cov = vec["labels"], vec.get("covered")
r = lab.renderer(); cats = [(c.value(), c.label()) for c in r.categories()]
check(r.type() == "categorizedSymbol" and [c[1] for c in cats[:6]] == ["other", "healthy_bank", "eroding_non_crab", "crab_edge", "crab_platform", "collapsed"], "labels are colored by the six classes")
i = lab.fields().indexOf("Class"); w = lab.editorWidgetSetup(i)
check(w.type() == "ValueMap" and len(w.config()["map"]) == 6, "Class is a dropdown of six")
check(lab.fieldConstraintsAndStrength(i).get(QgsFieldConstraints.ConstraintNotNull) == QgsFieldConstraints.ConstraintStrengthSoft, "an empty Class only warns (for a class of the person's own)")
check(cov is not None and not cov.readOnly() and not lab.readOnly(), "labels and covered can both be edited")
check(all(l.readOnly() for k, l in vec.items() if k not in ("labels", "covered")), "the outline layers are locked")
for l in layers:
    if l is not None and l.type() == QgsMapLayerType.RasterLayer:
        rr = l.renderer(); ce = rr.redContrastEnhancement() if rr.type() == "multibandcolor" else rr.contrastEnhancement()
        check(rr.alphaBand() == l.bandCount() and ce.contrastEnhancementAlgorithm() == QgsContrastEnhancement.NoEnhancement, f"{l.name()}: shown as is, no-data transparent")
sc = p.snappingConfig()
check(sc.enabled() and p.avoidIntersectionsMode() == Qgis.AvoidIntersectionsMode.AllowIntersections, "snapping on, overlapping polygons allowed")
area = vec["my_regions"].extent()
check(canvas.extent().contains(area) and canvas.extent().width() < 3 * area.width(), "opens zoomed to the labeling area")
# draw: a polygon with a class, one with only a subtype, and a covered outline
c = area.center()
box = lambda dx, dy, s: QgsGeometry.fromRect(QgsRectangle(c.x() + dx, c.y() + dy, c.x() + dx + s, c.y() + dy + s))
lab.startEditing(); ctx = lab.createExpressionContext()
f1 = QgsVectorLayerUtils.createFeature(lab, box(0, 0, 6), {i: 4}, ctx)
f2 = QgsVectorLayerUtils.createFeature(lab, box(8, 0, 4), {lab.fields().indexOf("subtype"): "mussel-bound edge"}, ctx)
check(lab.addFeatures([f1, f2]) and lab.commitChanges(), "a classed polygon and a subtype-only polygon are saved")
cov.startEditing()
f3 = QgsVectorLayerUtils.createFeature(cov, box(-5, -5, 25), {}, cov.createExpressionContext())
check(cov.addFeatures([f3]) and cov.commitChanges(), "a covered outline is saved")
rows = [dict(zip(lab.fields().names(), ft.attributes())) for ft in lab.getFeatures()]
who = {str(x["labeler"]) for x in rows} | {str(ft["labeler"]) for ft in cov.getFeatures()}
print("     labeler written on the polygons:", who)
check(len(rows) == 2 and all(x["labeler"] not in (None, "", "NULL") and str(x["labeler"]) != "NULL" for x in rows) and len(who) == 1, "who and when are filled in by themselves")
solo = QgsVectorLayer(lab.source(), "x", "ogr"); _, found = solo.loadDefaultStyle()
check(found and solo.renderer().type() == "categorizedSymbol", "the label file alone carries its colors and dropdown")
if png:
    ms = QgsMapSettings(); ms.setLayers([n.layer() for n in nodes if n.isVisible()]); ms.setDestinationCrs(p.crs())
    ms.setExtent(canvas.extent()); ms.setOutputSize(QSize(1400, 1000))
    job = QgsMapRendererParallelJob(ms); job.start(); job.waitForFinished(); job.renderedImage().save(png)
print("edited copy kept in", moved)
print("FAILED: " + "; ".join(fails) if fails else "ALL CHECKS PASSED")
sys.stdout.flush(); os._exit(1 if fails else 0)
