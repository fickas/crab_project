"""Rebuild the four-labeler regions of October 8 (same dividing lines), clipped to the real two-block outline.

The dividing lines are the ones measured from the user's two sketches in the chat "1cm panchromatic imagery
processing": three horizontal lines across block 2 (plus the top of the labeled area) and three parallel
diagonal lines across block 1. Neighbors share 10 m along each line.
"""
import sys, json, numpy as np, geopandas as gpd
from affine import Affine
from shapely.geometry import shape, box, Polygon, LineString
from shapely.ops import unary_union

CRS, HALF, BUF = "EPSG:6491", 5.0, 5.0
fp = gpd.read_file(sys.argv[1]).to_crs(CRS)
blocks = sorted(unary_union(list(fp.geometry)).geoms, key=lambda g: -g.area)      # block 1 (NW, larger), block 2 (SE)
fp1, fp2 = blocks
for i, b in enumerate(blocks, 1):
    print(f"block {i}: {b.area / 1e4:.2f} ha = {b.area / 4046.86:.1f} acres, bounds {[round(v, 1) for v in b.bounds]}")

# sketch pixel -> map transforms and line positions, as measured in October
s1 = (590.7 / 1263 + 600.2 / 1280) / 2
T1 = Affine(s1, 0, 323734.6 - 89 * s1, 0, -s1, 850457.5 + 70 * s1)
s2 = 334.7 / 1355
T2 = Affine(s2, 0, 324371.2 - 113 * s2, 0, -s2, 849726.0 + 89 * s2)
print("October extents assumed: block 1 left/top 323734.6 / 850457.5, block 2 left/top 324371.2 / 849726.0")

# block 2: horizontal bands
cuts2 = [(T2 * (0, y))[1] for y in (325, 628, 903, 1199)]
minx, miny, maxx, maxy = fp2.bounds
x0, x1 = minx - 50, maxx + 50
edges2 = cuts2 + [miny - 50]
bands2 = []
for i in range(4):
    top, bot = edges2[i], edges2[i + 1]
    bands2.append(box(x0, bot if i == 3 else bot - HALF, x1, top if i == 0 else top + HALF))
excluded2 = box(x0, cuts2[0], x1, maxy + 50).intersection(fp2.buffer(BUF))

# block 1: diagonal strips
fits = [(0.7984, 8.9), (0.7981, 184.1), (0.7984, 355.8)]
lines = [LineString([T1 * (x, m * x + c) for x in (0, 1400)]) for m, c in fits]
d = np.subtract(lines[0].coords[1], lines[0].coords[0]); d /= np.linalg.norm(d)
nrm = np.array([-d[1], d[0]])
if nrm[1] < 0: nrm = -nrm
offs = sorted((float(np.dot(nrm, np.mean(l.coords, axis=0))) for l in lines), reverse=True)
c = np.array(fp1.centroid.coords[0]); t = float(np.dot(nrm, c)); L = 3000
band = lambda lo, hi: Polygon([c + d * a + nrm * (s - t) for a, s in ((-L, lo), (L, lo), (L, hi), (-L, hi))])
edges1 = [offs[0] + 5000] + offs + [offs[2] - 5000]
strips1 = [band(edges1[i + 1] if i == 3 else edges1[i + 1] - HALF, edges1[i] if i == 0 else edges1[i] + HALF) for i in range(4)]

clip1, clip2 = fp1.buffer(BUF), fp2.buffer(BUF)
pieces = [("labeler_1", 1, "block 1 strip 1 (NE, creek banks)", strips1[0].intersection(clip1)),
          ("labeler_1", 2, "block 2 band 2 (2nd from top)", bands2[1].intersection(clip2)),
          ("labeler_2", 1, "block 1 strip 2 (main channel)", strips1[1].intersection(clip1)),
          ("labeler_2", 2, "block 2 band 3 (3rd from top)", bands2[2].intersection(clip2)),
          ("labeler_3", 1, "block 1 strip 3", strips1[2].intersection(clip1)),
          ("labeler_3", 2, "block 2 band 1 (top, below the flats)", bands2[0].intersection(clip2)),
          ("labeler_4", 1, "block 1 strip 4 (SW, platform and pools)", strips1[3].intersection(clip1)),
          ("labeler_4", 2, "block 2 band 4 (bottom, creek banks)", bands2[3].intersection(clip2))]
reg = gpd.GeoDataFrame([dict(labeler=a, block=b, piece=p, geometry=g) for a, b, p, g in pieces], crs=CRS)
reg["imagery_ha"] = [round(g.intersection(blocks[b - 1]).area / 1e4, 2) for g, b in zip(reg.geometry, reg.block)]
exc = gpd.GeoDataFrame([dict(note="not labeled (sand and mud flats); a few 'other' negatives only", geometry=excluded2)], crs=CRS)
out = sys.argv[2]
reg.to_file(out, layer="regions", driver="GPKG"); exc.to_file(out, layer="excluded", driver="GPKG")
gpd.GeoDataFrame([dict(block=i, acres=round(b.area / 4046.86, 1), geometry=b) for i, b in enumerate(blocks, 1)], crs=CRS).to_file(out, layer="flight_outline", driver="GPKG")
print(reg[["labeler", "block", "piece", "imagery_ha"]].to_string(index=False))
print("per labeler (ha):", reg.groupby("labeler").imagery_ha.sum().round(2).to_dict(), "| left out:", round(excluded2.area / 1e4, 2), "ha")
print("empty pieces:", int(reg.geometry.is_empty.sum()), "| strip spacing in block 1 (m):", round(offs[0] - offs[1], 1), round(offs[1] - offs[2], 1))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 11))
gpd.GeoSeries(blocks, crs=CRS).plot(ax=ax, color="#e9e4d4", edgecolor="black", linewidth=1.5)
cols = dict(labeler_1="#1f77b4", labeler_2="#ff7f0e", labeler_3="#9467bd", labeler_4="#17a2a2")
for _, r in reg.iterrows():
    gpd.GeoSeries([r.geometry], crs=CRS).plot(ax=ax, color=cols[r.labeler], alpha=0.33, edgecolor=cols[r.labeler], linewidth=2)
    p = r.geometry.representative_point(); ax.annotate(r.labeler, (p.x, p.y), ha="center", fontsize=11, weight="bold", color="white", bbox=dict(boxstyle="round", fc=cols[r.labeler], ec="none"))
exc.plot(ax=ax, facecolor="none", edgecolor="red", hatch="///", linewidth=1.5)
ax.set_title("Labeling regions over the real July 24 outline (black). Red hatching is left out."); ax.set_aspect("equal"); ax.set_xlabel("east, m (EPSG:6491)"); ax.set_ylabel("north, m")
plt.savefig(sys.argv[3], dpi=75, bbox_inches="tight")
