"""Robust pan/MS co-registration diagnostics (coarse scale, meters-level offsets).

pick_centers_both : picks test points where BOTH pan and MS have data, spread over a grid,
                    away from cell boundaries and footprint edges.
coarse_offsets    : resamples pan and MS to a common coarse grid (default 5 cm) over a large
                    window (default 60 m), so offsets up to ~±30 m are detectable; skips windows
                    with missing data; saves a side-by-side + red/cyan overlay figure per point.
Requires: rasterio, numpy, scipy, scikit-image, matplotlib
"""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.filters import window


def _nd(ds, override=None):
    """No-data value: explicit override, else the file's declared nodata, else 0."""
    if override is not None:
        return override
    return ds.nodata if ds.nodata is not None else 0


def pick_centers_both(pan_path, ms_path, grid=4, ovr_factor=64, margin_m=35.0, interior=0.15,
                      nodata=None):
    """One high-edge point per grid cell, only where pan AND MS (band 1) both have data.

    margin_m : keep points at least this far from any no-data, so a coarse window fits.
    interior : ignore the outer fraction of each cell, so points don't pile up on cell lines.
    """
    with rasterio.open(pan_path) as p, rasterio.open(ms_path) as m:
        h, w = p.height // ovr_factor, p.width // ovr_factor
        ndp, ndm = _nd(p, nodata), _nd(m, nodata)
        pan = p.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype("float32")
        tr = p.transform * p.transform.scale(p.width / w, p.height / h)
        ms1 = np.full((h, w), ndm, "float32")
        reproject(m.read(1, out_shape=(m.height // ovr_factor, m.width // ovr_factor),
                         resampling=Resampling.nearest).astype("float32"),
                  ms1, src_transform=m.transform * m.transform.scale(
                      m.width / (m.width // ovr_factor), m.height / (m.height // ovr_factor)),
                  src_crs=m.crs, dst_transform=tr, dst_crs=p.crs,
                  src_nodata=ndm, dst_nodata=ndm, resampling=Resampling.nearest)
    px_m = abs(tr.a)
    valid = (pan != ndp) & (ms1 != ndm)
    pan = np.where(valid, pan, np.median(pan[valid]))  # keep footprint edges out of the gradient
    valid = ndimage.binary_erosion(valid, iterations=max(1, int(margin_m / px_m)))
    print(f"both-valid fraction after margin: {valid.mean():.2f}")
    g = np.hypot(ndimage.sobel(pan, 0), ndimage.sobel(pan, 1))
    g = ndimage.uniform_filter(g, 5)
    g[~valid] = 0
    centers = []
    for i in range(grid):
        for j in range(grid):
            r0, r1 = i * h // grid, (i + 1) * h // grid
            c0, c1 = j * w // grid, (j + 1) * w // grid
            dr, dc = int((r1 - r0) * interior), int((c1 - c0) * interior)
            cell = g[r0 + dr:r1 - dr, c0 + dc:c1 - dc]
            if cell.size == 0 or cell.max() == 0:
                continue
            r, c = np.unravel_index(cell.argmax(), cell.shape)
            centers.append(tuple(float(v) for v in
                                 rasterio.transform.xy(tr, r0 + dr + r, c0 + dc + c)))
    print(f"{len(centers)} centers")
    return centers


def _to_grid(ds, bands, x, y, size_m, res_m, nd):
    n = int(round(size_m / res_m))
    dst_tr = from_origin(x - size_m / 2, y + size_m / 2, res_m, res_m)
    pad = 4 * max(ds.res)
    win = from_bounds(x - size_m / 2 - pad, y - size_m / 2 - pad,
                      x + size_m / 2 + pad, y + size_m / 2 + pad,
                      ds.transform).round_offsets().round_lengths()
    src = ds.read(list(bands), window=win, boundless=True, fill_value=nd).astype("float32")
    out = np.full((len(bands), n, n), nd, "float32")
    for i in range(len(bands)):
        reproject(src[i], out[i], src_transform=ds.window_transform(win), src_crs=ds.crs,
                  dst_transform=dst_tr, dst_crs=ds.crs, resampling=Resampling.average,
                  src_nodata=nd, dst_nodata=nd)
    return out


def coarse_offsets(pan_path, ms_path, centers, size_m=60.0, res_m=0.05,
                   rgb=(3, 2, 1), min_valid=0.9, fig_dir="/content/coreg_figs", show=True,
                   nodata=None):
    """Estimate pan-vs-MS offsets on a coarse common grid; save diagnostic figures.

    Reports shift in METERS (dy north-negative image rows, dx east). A shift means the MS
    content must move by (dx, -dy) meters to sit on the pan. Windows with less than
    min_valid data coverage in either image are skipped, not guessed.
    """
    import os
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    results = []
    with rasterio.open(pan_path) as p, rasterio.open(ms_path) as m:
        ndp, ndm = _nd(p, nodata), _nd(m, nodata)
        for k, (x, y) in enumerate(centers):
            pan = _to_grid(p, (1,), x, y, size_m, res_m, ndp)[0]
            ms = _to_grid(m, rgb, x, y, size_m, res_m, ndm)
            vp, vm = pan != ndp, (ms != ndm).all(0)
            cov = min(vp.mean(), vm.mean())
            if cov < min_valid:
                print(f"[{k}] ({x:.1f}, {y:.1f}): SKIPPED, data coverage {cov:.0%}")
                results.append(((x, y), None, None))
                continue
            gray = ms.mean(0)

            def norm(a, v):
                a = a.copy(); a[~v] = a[v].mean()
                return (a - a.mean()) / (a.std() + 1e-6)

            hw = window("hann", pan.shape)  # taper window edges: removes zero-shift bias
            shift, err, _ = phase_cross_correlation(norm(pan, vp) * hw, norm(gray, vm) * hw,
                                                    upsample_factor=10,
                                                    normalization=None)
            dy_m, dx_m = shift[0] * res_m, shift[1] * res_m
            print(f"[{k}] ({x:.1f}, {y:.1f}): dx={dx_m:+.2f} m, dy={dy_m:+.2f} m "
                  f"(|d|={np.hypot(dx_m, dy_m):.2f} m)  err={err:.3f}")
            results.append(((x, y), (dy_m, dx_m), float(err)))

            def stretch(a, v):
                lo, hi = np.percentile(a[v], (2, 98))
                return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)

            ps, gs = stretch(pan, vp), stretch(gray, vm)
            msrgb = np.dstack([stretch(ms[i], vm) for i in range(3)])
            overlay = np.dstack([ps, gs, gs])  # aligned -> gray; misaligned -> red/cyan fringes
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            for a_, im, t in zip(ax, [ps, msrgb, overlay],
                                 ["pan", "MS (RGB)", "overlay: red=pan, cyan=MS"]):
                a_.imshow(im, cmap="gray" if im.ndim == 2 else None)
                a_.set_title(t); a_.axis("off")
            fig.suptitle(f"[{k}] ({x:.1f}, {y:.1f})  dx={dx_m:+.2f} m  dy={dy_m:+.2f} m  err={err:.3f}")
            fig.tight_layout()
            fig.savefig(f"{fig_dir}/coreg_{k:02d}.png", dpi=110)
            plt.show() if show else plt.close(fig)
    return results
