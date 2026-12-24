"""8-bit, JPEG-compressed RGB COG for QGIS labeling, derived from the 5-band pansharpened COG.

Add to marsh_utils.py. Run AFTER materialize_pansharpened(): it reads the 5-band COG
(not the VRT), so no pansharpening is recomputed, and it takes stretch statistics from
the COG's overviews, so the stats pass is fast.

Output: 3-band Byte COG, JPEG-compressed, internal overviews, nodata carried as a
per-dataset mask (not as 0), so true-black pixels stay visible and edges stay clean.
Requires: rasterio, numpy, GDAL python bindings (osgeo).
"""
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from osgeo import gdal

gdal.UseExceptions()


def make_labeling_rgb(src_path, out_path, bands=(3, 2, 1), pct=(2, 98),
                      quality=85, cache_gb=8, limits=None, shared=False):
    """Write a QGIS-friendly 8-bit RGB COG from selected bands of src_path.

    bands   : 1-based band indices for (red, green, blue) on screen.
              CHECK YOUR BAND ORDER FIRST (the function prints band descriptions).
              Pansharpened outputs are ordered Blue, Green, Red, Red edge, NIR:
              true color = (3, 2, 1), color-infrared (NIR, R, G) = (5, 3, 2).
    pct     : low/high percentiles for the per-band linear stretch.
    quality : JPEG quality (85 is visually lossless for labeling; 90+ if you see artifacts).
    shared  : if True, use ONE stretch for all three bands (pooled percentiles). Keeps the bands'
              relative brightness, so true color looks natural instead of color-cast.
    limits  : optional [(lo, hi), ...] per band from an earlier run; reuse them so separate
              blocks / flights get identical colors. If None, computed from this file.
    Returns the (lo, hi) stretch limits per band, so you can reuse them across flights.
    """
    src_path, out_path = str(src_path), str(out_path)

    # 1. Stretch limits from a coarse read (uses the COG's overviews -> fast)
    with rasterio.open(src_path) as src:
        print("band descriptions:", src.descriptions)
        f = max(1, max(src.width, src.height) // 4000)
        small = src.read(list(bands),
                         out_shape=(len(bands), src.height // f, src.width // f),
                         resampling=Resampling.nearest, masked=True)
    if shared and limits is None:
        pooled = np.concatenate([arr.compressed()[arr.compressed() > 0] for arr in small])
        lo, hi = np.percentile(pooled, pct)
        limits = [(float(lo), float(hi))] * len(bands)
        print(f"shared stretch: {lo:.4g} .. {hi:.4g}")
    lims = []
    for i, (b, arr) in enumerate(zip(bands, small)):
        if limits is not None:
            lo, hi = limits[i]
        else:
            v = arr.compressed()
            v = v[v > 0]
            lo, hi = np.percentile(v, pct)
        lims.append((float(lo), float(hi)))
        print(f"band {b}: stretch {lo:.4g} .. {hi:.4g}" + (" (reused)" if limits is not None else ""))

    # 2. Lazy stretch to Byte, with the source mask carried as an alpha band
    opts = ["-ot", "Byte", "-a_nodata", "none"]
    for b in bands:
        opts += ["-b", str(b)]
    opts += ["-b", "mask", "-colorinterp", "red,green,blue,alpha"]
    for i, (lo, hi) in enumerate(lims, start=1):
        opts += [f"-scale_{i}", str(lo), str(hi), "0", "255"]
    vrt = out_path + ".stretch.vrt"
    gdal.Translate(vrt, src_path, format="VRT", options=opts)

    # 3. Write the COG; the COG driver turns the alpha into an internal mask for JPEG
    gdal.SetCacheMax(int(cache_gb * 1024**3))
    gdal.Translate(out_path, vrt, format="COG", creationOptions=[
        "COMPRESS=JPEG", f"QUALITY={quality}", "BIGTIFF=YES",
        "BLOCKSIZE=512", "NUM_THREADS=ALL_CPUS", "OVERVIEW_RESAMPLING=AVERAGE",
    ], callback=gdal.TermProgress_nocb)
    os.remove(vrt)
    return lims
