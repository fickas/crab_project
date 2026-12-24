"""Per-block MS->pan geometric correction, fitted from coarse_offsets() results.

block_labels           : finds the separate survey blocks (where pan AND MS both have data) and
                         which block each test point falls in.
fit_block_models       : per block, fits shift / affine / quadratic models to the offsets and reports
                         fit RMS and LEAVE-ONE-OUT RMS (honest error at points not used in the fit).
                         Picks the simplest model whose leave-one-out error is near the best.
warp_ms_to_pan_block   : builds two lazy VRTs per block: the pan cropped to the block, and the MS
                         (spectral bands only) corrected by the fitted model and resampled ONCE, directly onto
                         that pan grid. Feed both straight into build_pansharpen_vrt().
Requires: coreg_diagnostics.py (for _nd), rasterio, numpy, scipy, GDAL python bindings
"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from osgeo import gdal
from coreg_diagnostics import _nd

gdal.UseExceptions()
_NAMES = {0: "shift", 1: "affine", 2: "quadratic"}
_MIN_PTS = {0: 2, 1: 6, 2: 10}


def block_labels(pan_path, ms_path, centers, ovr_factor=64, min_frac=0.02, nodata=None):
    """Label connected survey blocks; return (label per center, {block: (left, bottom, right, top)})."""
    with rasterio.open(pan_path) as p, rasterio.open(ms_path) as m:
        ndp, ndm = _nd(p, nodata), _nd(m, nodata)
        h, w = p.height // ovr_factor, p.width // ovr_factor
        pan = p.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        tr = p.transform * p.transform.scale(p.width / w, p.height / h)
        ms1 = np.full((h, w), ndm, "float32")
        mh, mw = m.height // ovr_factor, m.width // ovr_factor
        reproject(m.read(1, out_shape=(mh, mw), resampling=Resampling.nearest).astype("float32"),
                  ms1, src_transform=m.transform * m.transform.scale(m.width / mw, m.height / mh),
                  src_crs=m.crs, dst_transform=tr, dst_crs=p.crs,
                  src_nodata=ndm, dst_nodata=ndm, resampling=Resampling.nearest)
    both = ndimage.binary_closing((pan != ndp) & (ms1 != ndm), iterations=5)
    lab, n = ndimage.label(both)
    sizes = ndimage.sum(both, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_frac * both.sum()]
    remap = {old: new for new, old in enumerate(keep, start=1)}      # 1 = largest block
    blocks = {}
    for old, new in remap.items():
        rr, cc = np.where(lab == old)
        x0, y0 = tr * (cc.min(), rr.min())
        x1, y1 = tr * (cc.max() + 1, rr.max() + 1)
        blocks[new] = (float(x0), float(y1), float(x1), float(y0))     # left, bottom, right, top
    inv = ~tr
    labels = []
    for x, y in centers:
        c, r = inv * (x, y)
        r, c = int(r), int(c)
        old = lab[r, c] if (0 <= r < h and 0 <= c < w) else 0
        labels.append(remap.get(old, 0))
    for b, bb in blocks.items():
        print(f"block {b}: {sum(l == b for l in labels)} points, bounds {tuple(round(v, 1) for v in bb)}")
    return labels, blocks


def _design(X, Y, order):
    cols = [np.ones_like(X)]
    if order >= 1:
        cols += [X, Y]
    if order >= 2:
        cols += [X * X, X * Y, Y * Y]
    return np.column_stack(cols)


def _fit(X, Y, dE, dN, order):
    A = _design(X, Y, order)
    return np.linalg.lstsq(A, dE, rcond=None)[0], np.linalg.lstsq(A, dN, rcond=None)[0]


def move_at(model, E, N):
    """Correction (meters east, meters north) the MS must move at ground point(s) E, N."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    A = _design(E - model["center"][0], N - model["center"][1], model["order"])
    return A @ model["cE"], A @ model["cN"]


def fit_block_models(results, labels, max_err=0.6, tolerance_cm=0.5):
    """Fit shift / affine / quadratic per block; choose by leave-one-out RMS.

    Uses dE = dx (east) and dN = -dy (north) from coarse_offsets(): how far MS must move.
    A higher-order model is chosen only if it beats the simpler one's leave-one-out RMS by more
    than tolerance_cm. Returns {block: model dict} for move_at() / warp_ms_to_pan_block().
    """
    models = {}
    for b in sorted(set(labels) - {0}):
        pts = [(x, y, s[1], -s[0]) for ((x, y), s, e), l in zip(results, labels)
               if l == b and s is not None and e is not None and e <= max_err]
        n = len(pts)
        print(f"\nblock {b}: {n} points")
        if n < 2:
            print("  too few points"); continue
        P = np.array(pts)
        cx, cy = P[:, 0].mean(), P[:, 1].mean()
        X, Y, dE, dN = P[:, 0] - cx, P[:, 1] - cy, P[:, 2], P[:, 3]
        stats = {}
        for order in (0, 1, 2):
            if n < _MIN_PTS[order]:
                print(f"  {_NAMES[order]:9s}: needs >= {_MIN_PTS[order]} points"); continue
            cE, cN = _fit(X, Y, dE, dN, order)
            A = _design(X, Y, order)
            res = np.hypot(dE - A @ cE, dN - A @ cN)
            loo = []
            for i in range(n):
                k = np.arange(n) != i
                e1, n1 = _fit(X[k], Y[k], dE[k], dN[k], order)
                a1 = _design(X[i:i + 1], Y[i:i + 1], order)
                loo.append(np.hypot(dE[i] - (a1 @ e1)[0], dN[i] - (a1 @ n1)[0]))
            loo = np.array(loo)
            stats[order] = dict(cE=cE, cN=cN, rms=np.sqrt((res ** 2).mean()),
                                loo=np.sqrt((loo ** 2).mean()), maxloo=loo.max())
            extra = ""
            if order == 1:
                extra = (f"  [scale E {cE[1] * 1e6:+.0f} ppm, N {cN[2] * 1e6:+.0f} ppm, "
                         f"rotation {np.degrees((cN[1] - cE[2]) / 2) * 3600:+.1f} arcsec]")
            print(f"  {_NAMES[order]:9s}: fit RMS {stats[order]['rms'] * 100:4.1f} cm | "
                  f"leave-one-out RMS {stats[order]['loo'] * 100:4.1f} cm, max {loo.max() * 100:4.1f} cm{extra}")
        best = min(stats)
        for order in sorted(stats):
            if stats[order]["loo"] < stats[best]["loo"] - tolerance_cm / 100:
                best = order
        s = stats[best]
        models[b] = dict(order=best, center=(cx, cy), cE=s["cE"], cN=s["cN"], n=n,
                         loo_cm=s["loo"] * 100)
        print(f"  -> chosen: {_NAMES[best]} (expected error ~{s['loo'] * 100:.1f} cm)")
    return models


def warp_ms_to_pan_block(pan_path, ms_path, block_bounds, model, out_dir, block_id,
                         ms_bands, pad_m=2.0, n_grid=15,
                         resampling="cubic", nodata=65535):
    """Return (pan_block_vrt, ms_block_vrt): both on the SAME pan grid for this block.

    The MS VRT applies the fitted correction via a GCP polynomial (order = model order, min 1)
    and resamples the MS once, directly to pan resolution. Nothing is computed until read.
    ms_bands : REQUIRED. Spectral bands of the delivered MS file to keep, in output order.
               For the July 2026 Wellfleet export (Blue, Green, Panchro, Red, Red edge, NIR)
               this is (1, 2, 4, 5, 6) -> output Blue, Green, Red, Red edge, NIR.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    l, b, r, t = block_bounds
    l, b, r, t = l - pad_m, b - pad_m, r + pad_m, t + pad_m
    with rasterio.open(pan_path) as p:
        win = from_bounds(l, b, r, t, p.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, p.width, p.height))
        ptr, crs = p.window_transform(win), p.crs.to_wkt()
        W, H = int(win.width), int(win.height)
    pan_vrt = out_dir / f"pan_block{block_id}.vrt"
    gdal.Translate(str(pan_vrt), str(pan_path), format="VRT",
                   srcWin=[int(win.col_off), int(win.row_off), W, H])

    with rasterio.open(ms_path) as m:
        mp = pad_m + 1.0
        mwin = from_bounds(l - mp, b - mp, r + mp, t + mp, m.transform).round_offsets().round_lengths()
        mwin = mwin.intersection(Window(0, 0, m.width, m.height))
        mtr = m.window_transform(mwin)
        mw, mh = int(mwin.width), int(mwin.height)
    cols, rows = np.meshgrid(np.linspace(0, mw, n_grid), np.linspace(0, mh, n_grid))
    cols, rows = cols.ravel(), rows.ravel()
    E = mtr.c + mtr.a * cols + mtr.b * rows
    N = mtr.f + mtr.d * cols + mtr.e * rows
    dE, dN = move_at(model, E, N)
    gcps = [gdal.GCP(float(e + de), float(n + dn), 0.0, float(c), float(r))
            for e, n, de, dn, c, r in zip(E, N, dE, dN, cols, rows)]
    gcp_vrt = out_dir / f"ms_block{block_id}_gcp.vrt"
    gdal.Translate(str(gcp_vrt), str(ms_path), format="VRT", bandList=list(ms_bands),
                   srcWin=[int(mwin.col_off), int(mwin.row_off), mw, mh],
                   GCPs=gcps, outputSRS=crs)
    ms_vrt = out_dir / f"ms_block{block_id}_corrected.vrt"
    gdal.Warp(str(ms_vrt), str(gcp_vrt), format="VRT",
              polynomialOrder=max(1, model["order"]),
              outputBounds=(ptr.c, ptr.f + ptr.e * H, ptr.c + ptr.a * W, ptr.f),
              width=W, height=H, dstSRS=crs, resampleAlg=resampling,
              srcNodata=nodata, dstNodata=nodata, multithread=True,
              warpOptions=["NUM_THREADS=ALL_CPUS"], warpMemoryLimit=2048)
    print(f"block {block_id}: {W} x {H} pan-grid pixels ({W * H / 1e9:.2f} Gpx), "
          f"model {_NAMES[model['order']]} -> {pan_vrt.name}, {ms_vrt.name}")
    return str(pan_vrt), str(ms_vrt)
