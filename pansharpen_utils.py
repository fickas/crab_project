"""Core pansharpening helpers: working copies, band selection, preflight, Brovey VRT, COG writing, checks."""
import os
import shutil
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from osgeo import gdal

gdal.UseExceptions()
TILED = ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "COMPRESS=DEFLATE",
         "PREDICTOR=2", "BIGTIFF=YES", "NUM_THREADS=ALL_CPUS"]


def shared_extent(pan_path, ms_path):
    """[left, top, right, bottom] of the overlap of two rasters, plus the pan CRS (headers only)."""
    with rasterio.open(pan_path) as p, rasterio.open(ms_path) as m:
        l, r = max(p.bounds.left, m.bounds.left), min(p.bounds.right, m.bounds.right)
        b, t = max(p.bounds.bottom, m.bounds.bottom), min(p.bounds.top, m.bounds.top)
        return [l, t, r, b], p.crs.to_wkt()


def prepare_working_copy(src, drive_copy, local_copy, proj_win, out_srs=None):
    """Local tiled copy: fetch it from Drive if it exists, else build it from the original once."""
    if os.path.exists(drive_copy):
        print(f"copying saved tiled copy from Drive: {os.path.basename(drive_copy)}")
        shutil.copy(drive_copy, local_copy)
        return
    print(f"building tiled copy from original (slow, one pass): {os.path.basename(src)}")
    gdal.SetCacheMax(4 * 1024 ** 3)
    gdal.Translate(local_copy, src, projWin=proj_win, outputSRS=out_srs,
                   creationOptions=TILED, callback=gdal.TermProgress_nocb)
    shutil.copy(local_copy, drive_copy)
    print(f"saved to Drive: {os.path.basename(drive_copy)}")


def select_spectral_bands(ms_path, wanted=("Blue", "Green", "Red", "Red edge", "NIR")):
    """Find the spectral bands by NAME, so a Panchro band in the MS file can't slip in."""
    key = lambda s: (s or "").lower().replace(" ", "").replace("_", "").replace("-", "")
    with rasterio.open(ms_path) as m:
        desc = list(m.descriptions)
    print("MS band names in file:", desc)
    lookup = {key(d): i + 1 for i, d in enumerate(desc) if d}
    missing = [w for w in wanted if key(w) not in lookup]
    if missing:
        raise ValueError(f"Band(s) {missing} not found by name. Set MS_BANDS by hand in Config, "
                         f"e.g. (1, 2, 4, 5, 6) for Blue, Green, Red, Red edge, NIR.")
    bands = tuple(lookup[key(w)] for w in wanted)
    print(f"using MS bands {bands} -> {list(wanted)}")
    return bands


def preflight_metadata(pan_path, ms_path):
    """Print size, resolution, dtype, nodata and CRS of both rasters."""
    with rasterio.open(pan_path) as p, rasterio.open(ms_path) as m:
        for tag, d in (("PAN", p), ("MS ", m)):
            print(f"{tag}: {d.width} x {d.height} x {d.count}  res={d.res[0]:.5f} m  "
                  f"dtype={d.dtypes[0]}  nodata={d.nodata}  crs={d.crs.to_string()}")
        if p.crs != m.crs:
            print("!! CRS labels differ")


def build_pansharpen_vrt(pan_path, ms_path, vrt_path, ms_bands=(1, 2, 3, 4, 5),
                         weights=None, resampling="Cubic", nodata=None, num_threads="ALL_CPUS"):
    """Lazy weighted-Brovey pansharpening VRT on the pan grid."""
    pan_path, ms_path = Path(pan_path).resolve(), Path(ms_path).resolve()
    n = len(ms_bands)
    weights = weights or [1.0 / n] * n
    nodata_xml = f"<NoData>{nodata}</NoData>" if nodata is not None else ""
    spectral = "\n".join(f'''    <SpectralBand dstBand="{i}">
      <SourceFilename relativeToVRT="0">{ms_path}</SourceFilename>
      <SourceBand>{b}</SourceBand>
    </SpectralBand>''' for i, b in enumerate(ms_bands, start=1))
    xml = f"""<VRTDataset subClass="VRTPansharpenedDataset">
  <PansharpeningOptions>
    <Algorithm>WeightedBrovey</Algorithm>
    <AlgorithmOptions><Weights>{",".join(f"{w:g}" for w in weights)}</Weights></AlgorithmOptions>
    <Resampling>{resampling}</Resampling>
    <NumThreads>{num_threads}</NumThreads>
    {nodata_xml}
    <SpatialExtentAdjustment>Intersection</SpatialExtentAdjustment>
    <PanchroBand>
      <SourceFilename relativeToVRT="0">{pan_path}</SourceFilename>
      <SourceBand>1</SourceBand>
    </PanchroBand>
{spectral}
  </PansharpeningOptions>
</VRTDataset>"""
    Path(vrt_path).write_text(xml)
    return gdal.Open(str(vrt_path))


def set_band_names(path, names):
    """Write band names into a VRT (or into a .aux.xml sidecar for a finished GeoTIFF)."""
    mode = gdal.GA_Update if str(path).endswith(".vrt") else gdal.GA_ReadOnly
    ds = gdal.Open(str(path), mode)
    for i, n in enumerate(names, 1):
        ds.GetRasterBand(i).SetDescription(n)
    ds = None


def materialize_pansharpened(vrt_path, out_path, cache_gb=16):
    """Write the pansharpening VRT to a Cloud-Optimized GeoTIFF (lossless DEFLATE)."""
    gdal.SetCacheMax(int(cache_gb * 1024 ** 3))
    gdal.Translate(str(out_path), str(vrt_path), format="COG",
                   creationOptions=["COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=YES",
                                    "BLOCKSIZE=512", "NUM_THREADS=ALL_CPUS"],
                   callback=gdal.TermProgress_nocb)


def check_ndvi_invariance(ps_path, ms_path, red=3, nir=5, win=2048, n_windows=8, seed=0,
                          nodata=65535):
    """NDVI of pansharpened output vs corrected MS (same grid), in windows that contain data.

    Pixels that are no-data in either image are ignored. Expect max |dNDVI| ~1e-3 or less.
    """
    rng = np.random.default_rng(seed)
    with rasterio.open(ps_path) as ps, rasterio.open(ms_path) as ms:
        assert ps.shape == ms.shape, "compare against the corrected MS on the pan grid"
        wh, ww = min(win, ps.height), min(win, ps.width)
        done = tries = 0
        while done < n_windows and tries < 50 * n_windows:
            tries += 1
            row = int(rng.integers(0, ps.height - wh + 1))
            col = int(rng.integers(0, ps.width - ww + 1))
            w = Window(col, row, ww, wh)
            a = ps.read([red, nir], window=w).astype("f8")
            b = ms.read([red, nir], window=w).astype("f8")
            ok = (a != nodata).all(0) & (b != nodata).all(0) & (a.sum(0) > 0) & (b.sum(0) > 0)
            if ok.mean() < 0.2:
                continue
            ndvi = lambda x: (x[1] - x[0]) / (x[1] + x[0])
            d = np.abs(ndvi(a) - ndvi(b))[ok]
            print(f"  window row={row} col={col}: {ok.mean():.0%} data | "
                  f"max |dNDVI| {d.max():.1e} | p99 {np.percentile(d, 99):.1e}")
            done += 1
        if done == 0:
            print("  no windows with enough data found")
