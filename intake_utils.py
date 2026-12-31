"""Intake of a delivered flight: work out what was handed over, check it, and standardize it.

A delivery can arrive in several forms, and later notebooks should not have to care which:

    unsharpened         multispectral (MS) at its own resolution plus a separate, finer pan
    sharpened_6band     one file on the pan grid holding sharpened MS bands and the pan
    sharpened_plus_pan  sharpened MS bands on the pan grid, with the pan in a separate file
    upsampled           MS on the pan grid but with no pan-scale detail (resampled, not sharpened)

Typical use (see notebooks/01_intake.ipynb):

    inv   = inventory(folder)                       # one record per raster, metadata only
    case  = detect_case(inv)                        # which form it is, and which file plays which role
    checks = run_checks(case)                       # layout, fill, band names, alignment, spectral
    dec   = decide(case, checks)                    # ready / needs_sharpening / blocked ...
    outs  = standardize(case, out_dir) if dec["status"] == "ready" else {}
    write_manifest(path, inv, case, checks, dec, outs)

Needs numpy, scipy and rasterio. Everything reads small windows, so it is safe on very large files.
"""
import datetime
import glob
import json
import os
from xml.sax.saxutils import escape

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
from scipy import ndimage, signal

SPECTRAL = ["Blue", "Green", "Red", "Red edge", "NIR"]     # canonical order of the output bands
PAN = "Panchro"
CASES = ("unsharpened", "sharpened_6band", "sharpened_plus_pan", "upsampled")


# ---------------------------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------------------------
def canonical_band(name):
    """Map a band description found in a file to one of SPECTRAL, PAN, or None."""
    if not name:
        return None
    s = str(name).lower().replace("_", " ").replace("-", " ").strip()
    if "pan" in s:
        return PAN
    if "nir" in s or "infra" in s:
        return "NIR"
    if "edge" in s or s in ("re", "rededge"):
        return "Red edge"
    if "red" in s:
        return "Red"
    if "green" in s:
        return "Green"
    if "blue" in s:
        return "Blue"
    return None


def _role(info):
    name = info["name"].lower()
    if info["count"] == 1:
        if info["dtype"].startswith("float") or any(k in name for k in ("dem", "dsm", "dtm", "elev")):
            return "dem"
        return "pan"
    if info["count"] in (3, 4) and info["dtype"] == "uint8":
        return "display"
    if info["count"] >= 5:
        return "ms"
    return "unknown"


def inventory(sources, patterns=("*.tif", "*.tiff"), recursive=False, band_order=None):
    """Describe the delivered rasters without reading imagery.

    sources: a folder, a file, or a list mixing both. Listing the files one by one is the safe choice
             when a folder also holds rasters made later (working copies, earlier outputs).
    band_order: optional {file name: [band names in file order]} for files that carry no band names.
    Returns a list of dicts (one per file), sorted by name.
    """
    band_order = band_order or {}
    files = []
    for src in ([sources] if isinstance(sources, str) else list(sources)):
        if os.path.isdir(src):
            for pat in patterns:
                files += glob.glob(os.path.join(src, "**", pat) if recursive else os.path.join(src, pat),
                                   recursive=recursive)
        elif os.path.exists(src):
            files.append(src)
        else:
            raise FileNotFoundError(f"not found: {src}")
    files = [os.path.abspath(f) for f in files]      # the manifest must not depend on the working directory
    out = []
    for path in sorted(set(files)):
        with rasterio.open(path) as src:
            desc = list(band_order.get(os.path.basename(path)) or src.descriptions)
            bands = [canonical_band(d) for d in desc]
            info = dict(
                path=path, name=os.path.basename(path), count=src.count, dtype=src.dtypes[0],
                width=src.width, height=src.height, res_cm=round(abs(src.transform.a) * 100, 4),
                crs=src.crs.to_string() if src.crs else None, nodata=src.nodata,
                descriptions=[d for d in desc], bands=bands,
                named=all(b is not None for b in bands) and len(set(bands)) == len(bands),
                tiled=src.block_shapes[0][1] < src.width, block=list(src.block_shapes[0]),
                compression=src.compression.value if src.compression else None,
                overviews=len(src.overviews(1)), bounds=[round(v, 3) for v in src.bounds],
                size_gb=round(os.path.getsize(path) / 1e9, 2),
                names_from="manifest" if os.path.basename(path) in band_order else "file")
        info["role"] = _role(info)
        out.append(info)
    return out


def inventory_table(inv):
    """A pandas DataFrame of the inventory, for display in a notebook."""
    import pandas as pd
    rows = [dict(file=i["name"], role=i["role"], bands=i["count"], res_cm=i["res_cm"],
                 size=f'{i["width"]} x {i["height"]}', dtype=i["dtype"], nodata=i["nodata"],
                 tiled=i["tiled"], overviews=i["overviews"], gb=i["size_gb"],
                 band_names=", ".join(b or "?" for b in i["bands"]) if i["count"] > 1 else "")
            for i in inv]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# reading small pieces of big rasters
# ---------------------------------------------------------------------------------------------
def _fill_values(src):
    vals = set()
    if src.nodata is not None and not np.isnan(src.nodata):
        vals.add(float(src.nodata))
    if src.dtypes[0] == "uint16":
        vals |= {0.0, 65535.0}
    elif src.dtypes[0] == "uint8":
        vals |= {0.0}
    return vals


def read_window(path, band, cx, cy, size_m, res_m, resampling=None):
    """Read a square of size_m centered on (cx, cy), resampled to res_m. Fill becomes NaN."""
    with rasterio.open(path) as src:
        native = abs(src.transform.a)
        if resampling is None:
            resampling = Resampling.average if res_m > native * 1.01 else Resampling.cubic
        n = max(8, int(round(size_m / res_m)))
        h = size_m / 2
        win = from_bounds(cx - h, cy - h, cx + h, cy + h, src.transform)
        bands = [band] if np.isscalar(band) else list(band)
        fill = _fill_values(src)
        raw = src.read(bands, window=win, boundless=True, fill_value=(src.nodata if src.nodata is not None else 0))
        bad = np.zeros(raw.shape[1:], bool)
        for v in fill:
            bad |= (raw == v).any(0)
        bad |= ~np.isfinite(raw.astype("float64")).all(0)
        a = src.read(bands, window=win, out_shape=(len(bands), n, n), boundless=True,
                     fill_value=(src.nodata if src.nodata is not None else 0), resampling=resampling).astype("float64")
        badf = ndimage.zoom(bad.astype("float32"), (n / bad.shape[0], n / bad.shape[1]), order=1) > 0.01 \
            if bad.any() else np.zeros((n, n), bool)
        a[:, badf[:n, :n]] = np.nan
    return a[0] if np.isscalar(band) else a


def valid_nodes(path, band=1, n=40, probe=4):
    """Coarse map of where a raster holds imagery: probes a grid of tiny windows. Returns (xs, ys, ok)."""
    with rasterio.open(path) as src:
        fill = _fill_values(src)
        if src.overviews(band):                      # one small read from the overviews instead of n * n probes
            k = 4
            a = src.read(band, out_shape=(n * k, n * k), resampling=Resampling.nearest).astype("float64")
            bad = ~np.isfinite(a)
            for v in fill:
                bad |= a == v
            ok = ~bad.reshape(n, k, n, k).any((1, 3)) & (a.reshape(n, k, n, k).std((1, 3)) > 0)
            b = src.bounds
            xs = b.left + (np.arange(n) + 0.5) * (b.right - b.left) / n
            ys = b.top - (np.arange(n) + 0.5) * (b.top - b.bottom) / n
            return xs, ys, ok
        cols = np.linspace(probe, src.width - 2 * probe, n).astype(int)
        rows = np.linspace(probe, src.height - 2 * probe, n).astype(int)
        ok = np.zeros((n, n), bool)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                a = src.read(band, window=rasterio.windows.Window(int(c), int(r), probe, probe)).astype("float64")
                ok[i, j] = np.isfinite(a).all() and not any((a == v).any() for v in fill) and a.std() > 0
        xs, _ = rasterio.transform.xy(src.transform, [0] * n, cols.tolist())
        _, ys = rasterio.transform.xy(src.transform, rows.tolist(), [0] * n)
    return np.array(xs), np.array(ys), ok


def pick_centers(ref_path, ref_band, others, n=24, size_m=16.0, seed=0, max_fill=0.02):
    """Choose up to n window centers where the reference and every other raster hold imagery.

    others: list of (path, band). Centers are spread over the valid area, away from its edges.
    """
    xs, ys, ok = valid_nodes(ref_path, ref_band)
    step = max(abs(xs[1] - xs[0]), abs(ys[1] - ys[0]))
    inner = ndimage.binary_erosion(ok, iterations=max(1, int(np.ceil(size_m / step)))) if step > 0 else ok
    cand = np.argwhere(inner if inner.sum() >= n else ok)
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    centers = []
    for i, j in cand:
        cx = xs[j] + rng.uniform(-0.3, 0.3) * step
        cy = ys[i] + rng.uniform(-0.3, 0.3) * step
        good = True
        for p, b in [(ref_path, ref_band)] + list(others):
            a = read_window(p, b, cx, cy, size_m, size_m / 32)
            if np.isnan(a).mean() > max_fill:
                good = False
                break
        if good:
            centers.append((float(cx), float(cy)))
        if len(centers) >= n:
            break
    return centers


# ---------------------------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------------------------
def _edges(a, sigma=1.5):
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    g = ndimage.gaussian_filter(a, sigma)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def _phase_shift(ref, tgt, max_shift_px):
    """Shift (dx, dy) in pixels to apply to tgt so that it lines up with ref, plus a quality score."""
    n0, n1 = ref.shape
    w = np.outer(np.hanning(n0), np.hanning(n1))
    A = np.fft.fft2((ref - ref.mean()) * w)
    B = np.fft.fft2((tgt - tgt.mean()) * w)
    R = A * np.conj(B)
    R /= np.maximum(np.abs(R), 1e-12)
    r = np.fft.fftshift(np.fft.ifft2(R).real)
    r = ndimage.gaussian_filter(r, 1.0)
    c0, c1 = n0 // 2, n1 // 2
    m = int(max_shift_px)
    sub = r[c0 - m:c0 + m + 1, c1 - m:c1 + m + 1]
    i, j = np.unravel_index(sub.argmax(), sub.shape)
    peak = sub[i, j]

    def refine(v, k):
        if 0 < k < len(v) - 1:
            d = v[k - 1] - 2 * v[k] + v[k + 1]
            return k + (0.5 * (v[k - 1] - v[k + 1]) / d if d != 0 else 0.0)
        return float(k)
    fi, fj = refine(sub[:, j], i), refine(sub[i, :], j)
    quality = float(peak / (np.abs(sub).mean() + 1e-12))
    return float(fj - m), float(fi - m), quality


def _band_pass(a, lo_px, hi_px):
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    return ndimage.gaussian_filter(a, lo_px) - ndimage.gaussian_filter(a, hi_px)


def _ncc_shift(ref, tgt, max_shift_px):
    """Like _phase_shift, but by normalized cross-correlation and blind to the sign of the relation.

    Used to match two different kinds of image (a band ratio against pan brightness), where one may be
    bright exactly where the other is dark. The quality score is the correlation at the best match."""
    m = int(max_shift_px)
    n0, n1 = ref.shape
    core = tgt[m:n0 - m, m:n1 - m]
    core = core - core.mean()
    c = signal.fftconvolve(ref - ref.mean(), core[::-1, ::-1], mode="valid")
    ones = np.ones_like(core)
    s1 = signal.fftconvolve(ref, ones, mode="valid")
    s2 = signal.fftconvolve(ref * ref, ones, mode="valid")
    den = np.sqrt(np.maximum(s2 - s1 * s1 / core.size, 1e-12) * max((core * core).sum(), 1e-12))
    a = np.abs(c / den)
    i, j = np.unravel_index(a.argmax(), a.shape)

    def refine(v, k):
        if 0 < k < len(v) - 1:
            d = v[k - 1] - 2 * v[k] + v[k + 1]
            return k + (0.5 * (v[k - 1] - v[k + 1]) / d if d != 0 else 0.0)
        return float(k)
    return float(refine(a[i], j) - m), float(refine(a[:, j], i) - m), float(a[i, j])


def _summarize(pts, grid_m, min_quality):
    good = [p for p in pts if p["quality"] >= min_quality]
    out = dict(points=pts, n_measured=len(pts), n_used=len(good), grid_cm=grid_m * 100)
    if good:
        d = np.array([[p["dx"], p["dy"]] for p in good])
        mag = np.hypot(d[:, 0], d[:, 1])
        med = np.median(d, axis=0)
        out.update(median_dx_cm=float(med[0] * 100), median_dy_cm=float(med[1] * 100),
                   median_cm=float(np.hypot(*med) * 100), p90_cm=float(np.percentile(mag, 90) * 100),
                   p10_cm=float(np.percentile(mag, 10) * 100), p75_cm=float(np.percentile(mag, 75) * 100),
                   max_cm=float(mag.max() * 100),
                   scatter_cm=float(np.median(np.hypot(d[:, 0] - med[0], d[:, 1] - med[1])) * 100))
        if len(good) >= 4:
            # how well each window agrees with the window nearest to it: small when the offset changes
            # smoothly across the flight, as large as the scatter when the measurements are just noisy
            xy = np.array([[p["x"], p["y"]] for p in good])
            dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
            np.fill_diagonal(dist, np.inf)
            nn = dist.argmin(1)
            out["neighbour_cm"] = float(np.median(np.hypot(*(d - d[nn]).T)) * 100)
    return out


def measure_offsets(ref_fn, tgt_fn, centers, size_m=16.0, grid_m=0.02, max_shift_m=0.6, min_quality=None,
                    method="phase", band_m=(0.12, 0.60)):
    """Offset of a target image against a reference at each center, by correlating their edges.

    ref_fn, tgt_fn: functions (cx, cy, size_m, grid_m) -> 2-D array on the same grid.
    Returns dict with per-point offsets (meters, east and north positive) and a robust summary.
    'dx, dy' is how far the target would have to move to sit on the reference.

    method="phase" correlates edge maps and suits two images of the same kind. method="ncc" correlates
    the images themselves at scales between band_m (meters), ignoring sign, and suits a band ratio
    against pan brightness.
    """
    if min_quality is None:
        min_quality = 6.0 if method == "phase" else 0.2
    pts = []
    for cx, cy in centers:
        a, b = ref_fn(cx, cy, size_m, grid_m), tgt_fn(cx, cy, size_m, grid_m)
        if a is None or b is None or np.isnan(a).mean() > 0.05 or np.isnan(b).mean() > 0.05:
            continue
        if method == "phase":
            dx, dy, q = _phase_shift(_edges(a), _edges(b), max_shift_m / grid_m)
        else:
            lo, hi = band_m[0] / grid_m, band_m[1] / grid_m
            dx, dy, q = _ncc_shift(_band_pass(a, lo, hi), _band_pass(b, lo, hi), max_shift_m / grid_m)
        pts.append(dict(x=cx, y=cy, dx=dx * grid_m, dy=-dy * grid_m, quality=q))
    return _summarize(pts, grid_m, min_quality)


def detail_score(ms_path, ms_band, pan_path, pan_band, centers, size_m=4.0):
    """Does a band on the pan grid carry pan-scale detail (sharpened) or not (only resampled)?

    Compares the finest-scale content of the band with that of the pan in each window. Returns the
    median correlation of the two and the median ratio of their relative strengths. A sharpened band
    scores near 1 on both; a band that was only resampled onto the grid scores near 0.
    """
    with rasterio.open(pan_path) as p:
        res = abs(p.transform.a)
    cors, ratios = [], []
    for cx, cy in centers:
        a = read_window(ms_path, ms_band, cx, cy, size_m, res, Resampling.cubic)
        b = read_window(pan_path, pan_band, cx, cy, size_m, res, Resampling.nearest)
        if np.isnan(a).any() or np.isnan(b).any() or a.std() == 0 or b.std() == 0:
            continue
        ha, hb = a - ndimage.gaussian_filter(a, 0.8), b - ndimage.gaussian_filter(b, 0.8)
        ha, hb = ha[4:-4, 4:-4], hb[4:-4, 4:-4]
        if ha.std() == 0 or hb.std() == 0:
            cors.append(0.0); ratios.append(0.0); continue
        cors.append(float(np.corrcoef(ha.ravel(), hb.ravel())[0, 1]))
        ratios.append(float((ha.std() / a.mean()) / (hb.std() / b.mean())))
    if not cors:
        return dict(n=0, correlation=float("nan"), strength=float("nan"))
    return dict(n=len(cors), correlation=float(np.median(cors)), strength=float(np.median(ratios)))


def _nd(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


# ---------------------------------------------------------------------------------------------
# case detection
# ---------------------------------------------------------------------------------------------
def detect_case(inv, overrides=None, n_windows=12, seed=0):
    """Decide which form of delivery this is and which file plays which role.

    overrides: optional dict with any of 'case', 'pan' (file name), 'ms' (file name), 'native_ms',
               'dem' to force a choice. Returns a dict; 'problems' is non-empty when it cannot decide.
    """
    ov = overrides or {}
    by_name = {i["name"]: i for i in inv}
    case = dict(case=None, reasons=[], problems=[], pan=None, sharp=None, native_ms=None, dem=None,
                detail=None, overridden=sorted(ov))
    pans = [i for i in inv if i["role"] == "pan"]
    mss = [i for i in inv if i["role"] == "ms"]
    dems = [i for i in inv if i["role"] == "dem"]
    if ov.get("dem") in by_name:
        case["dem"] = by_name[ov["dem"]]["path"]
    elif len(dems) == 1:
        case["dem"] = dems[0]["path"]
    elif len(dems) > 1:
        case["reasons"].append(f"{len(dems)} elevation rasters found; none chosen (set overrides['dem'])")

    for m in mss:
        if not m["named"]:
            case["problems"].append(
                f"{m['name']}: band names are missing or ambiguous ({m['descriptions']}). "
                f"Give the order in BAND_ORDER, e.g. {{'{m['name']}': {SPECTRAL + [PAN]}}}.")
    if case["problems"]:
        return case

    # the pan: a separate single-band file if there is one, else a Panchro band inside an MS file
    sep = by_name.get(ov.get("pan")) or (min(pans, key=lambda i: i["res_cm"]) if pans else None)
    if len(pans) > 1 and "pan" not in ov:
        same = [p for p in pans if abs(p["res_cm"] - sep["res_cm"]) < 0.05 * sep["res_cm"]]
        if len(same) > 1:
            case["problems"].append("more than one candidate pan file at the same resolution: "
                                    + ", ".join(p["name"] for p in same) + ". Set overrides['pan'].")
            return case
    internal = [m for m in mss if PAN in m["bands"]]
    finest_internal = min(internal, key=lambda i: i["res_cm"]) if internal else None
    if sep is not None and (finest_internal is None or sep["res_cm"] <= finest_internal["res_cm"] * 1.02):
        case["pan"] = dict(path=sep["path"], band=1, res_cm=sep["res_cm"], internal=False)
    elif finest_internal is not None:
        case["pan"] = dict(path=finest_internal["path"], band=finest_internal["bands"].index(PAN) + 1,
                           res_cm=finest_internal["res_cm"], internal=True)
    else:
        case["problems"].append("no panchromatic band found: no single-band pan file and no band named Panchro.")
        return case
    pan_res = case["pan"]["res_cm"]

    def spec(m):
        missing = [b for b in SPECTRAL if b not in m["bands"]]
        return None if missing else {b: m["bands"].index(b) + 1 for b in SPECTRAL}

    usable = []
    for m in mss:
        s = spec(m)
        if s is None:
            case["reasons"].append(f"{m['name']} ignored: lacks " + ", ".join(b for b in SPECTRAL if b not in m["bands"]))
        else:
            usable.append((m, s))
    if not usable:
        case["problems"].append("no multispectral file with all five spectral bands was found.")
        return case
    fine = [(m, s) for m, s in usable if m["res_cm"] <= pan_res * 1.3]
    coarse = [(m, s) for m, s in usable if m["res_cm"] > pan_res * 1.3]
    if ov.get("ms") in by_name:
        fine = [(m, s) for m, s in usable if m["name"] == ov["ms"]] if by_name[ov["ms"]]["res_cm"] <= pan_res * 1.3 else []
        coarse = [(m, s) for m, s in usable if m["name"] == ov["ms"]] if not fine else coarse
    if ov.get("native_ms") in by_name:
        coarse = [(m, s) for m, s in usable if m["name"] == ov["native_ms"]]
    for group, label in ((fine, "on the pan grid"), (coarse, "coarser than the pan")):
        if len(group) > 1:
            case["problems"].append(f"more than one multispectral file {label}: "
                                    + ", ".join(m["name"] for m, _ in group) + ". Set overrides['ms'] or ['native_ms'].")
    if case["problems"]:
        return case
    if coarse:
        m, s = coarse[0]
        case["native_ms"] = dict(path=m["path"], bands=s, res_cm=m["res_cm"])

    if fine:
        m, s = fine[0]
        case["sharp"] = dict(path=m["path"], bands=s, res_cm=m["res_cm"])
        centers = pick_centers(case["pan"]["path"], case["pan"]["band"], [(m["path"], s["Green"])],
                               n=n_windows, size_m=4.0, seed=seed)
        d = detail_score(m["path"], s["Green"], case["pan"]["path"], case["pan"]["band"], centers)
        case["detail"] = d
        sharpened = d["n"] > 0 and d["correlation"] >= 0.5 and d["strength"] >= 0.5
        case["reasons"].append(
            f"{m['name']} is on the pan grid ({m['res_cm']} cm vs pan {pan_res} cm); its fine detail "
            f"matches the pan's with correlation {d['correlation']:.2f} and relative strength {d['strength']:.2f} "
            f"over {d['n']} windows, so it is {'sharpened' if sharpened else 'resampled only, not sharpened'}.")
        if d["n"] == 0:
            case["problems"].append("could not find windows where both the pan and the multispectral file hold imagery.")
            return case
        if sharpened:
            case["case"] = "sharpened_6band" if case["pan"]["internal"] and case["pan"]["path"] == m["path"] else "sharpened_plus_pan"
        else:
            case["case"] = "upsampled"
            if not case["native_ms"]:
                case["native_ms"] = dict(path=m["path"], bands=s, res_cm=m["res_cm"])
            case["sharp"] = None
    else:
        case["case"] = "unsharpened"
        m = coarse[0][0]
        case["reasons"].append(f"{m['name']} is at {m['res_cm']} cm, coarser than the pan at {pan_res} cm, so it has not been sharpened.")
    if case["pan"]["internal"]:
        case["reasons"].append("the pan is a band inside the multispectral file; no separate pan file was used.")
    if ov.get("case"):
        if ov["case"] not in CASES:
            case["problems"].append(f"overrides['case'] must be one of {CASES}")
        else:
            case["reasons"].append(f"case forced to {ov['case']} by override (detected: {case['case']})")
            case["case"] = ov["case"]
    return case


# ---------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------
def _check(name, status, detail, **numbers):
    return dict(name=name, status=status, detail=detail, **numbers)


def check_layout(inv, case):
    """Files stored in strips, without overviews, or with fill that is not declared as no-data."""
    out = []
    used = {case[k]["path"] for k in ("pan", "sharp", "native_ms") if case.get(k)} | ({case["dem"]} if case.get("dem") else set())
    for i in inv:
        if i["path"] not in used:
            continue
        notes = []
        if not i["tiled"]:
            notes.append("stored in strips (slow to read in pieces)")
        if i["overviews"] == 0:
            notes.append("no overviews (slow to view in QGIS)")
        with rasterio.open(i["path"]) as src:
            fill = _fill_values(src) - ({float(src.nodata)} if src.nodata is not None else set())
            n = 24
            cols = np.linspace(0, src.width - 4, n).astype(int); rows = np.linspace(0, src.height - 4, n).astype(int)
            found = set()
            for r in rows[[0, -1]].tolist() + rows[::6].tolist():
                for c in cols[[0, -1]].tolist() + cols[::6].tolist():
                    a = src.read(1, window=rasterio.windows.Window(int(c), int(r), 4, 4))
                    if a.min() == a.max() and float(a.flat[0]) in fill:
                        found.add(float(a.flat[0]))
        if found:
            notes.append("has fill value(s) " + ", ".join(str(int(v)) for v in sorted(found))
                         + f" not declared as no-data (declared: {i['nodata']})")
        out.append(_check(f"layout: {i['name']}", "warn" if notes else "pass",
                          "; ".join(notes) if notes else "tiled, with overviews, fill declared",
                          undeclared_fill=sorted(found)))
    return out


def check_grids(inv, case):
    """Do the files share a coordinate system, and do the sharpened bands sit exactly on the pan's pixels?"""
    out = []
    by_path = {i["path"]: i for i in inv}
    paths = [case[k]["path"] for k in ("pan", "sharp", "native_ms") if case.get(k)]
    crs = {by_path[p]["crs"] for p in paths}
    out.append(_check("coordinate system", "pass" if len(crs) == 1 else "warn",
                      "all files share " + str(next(iter(crs))) if len(crs) == 1
                      else "files carry different CRS labels: " + ", ".join(f"{by_path[p]['name']}={by_path[p]['crs']}" for p in paths)))
    if case.get("sharp") and case["sharp"]["path"] != case["pan"]["path"]:
        with rasterio.open(case["pan"]["path"]) as p, rasterio.open(case["sharp"]["path"]) as s:
            same = p.transform.almost_equals(s.transform, precision=1e-6) and (p.width, p.height) == (s.width, s.height)
            frac = ((s.transform.c - p.transform.c) / p.transform.a) % 1, ((s.transform.f - p.transform.f) / p.transform.e) % 1
        case["same_grid"] = bool(same)
        out.append(_check("pixel grid", "pass" if same else "warn",
                          "sharpened bands and pan share the same pixel grid" if same else
                          f"sharpened bands and pan are on different grids (origin differs by {frac[0]:.2f}, {frac[1]:.2f} "
                          "of a pixel, or the extents differ); the bands will be resampled onto the pan grid"))
    else:
        case["same_grid"] = True
    return out


def _measure_many(ref_fn, tgt_fns, centers, size_m, grid_m, **kw):
    """measure_offsets for several targets, one window at a time, so each window is read only once."""
    pts = {k: [] for k in tgt_fns}
    for c in centers:
        for k, fn in tgt_fns.items():
            pts[k] += measure_offsets(ref_fn, fn, [c], size_m=size_m, grid_m=grid_m, min_quality=-1e9, **kw)["points"]
    out = {}
    for k, p in pts.items():
        out[k] = _summarize(p, grid_m, 6.0 if kw.get("method", "phase") == "phase" else 0.2)
    return out


def _verdict(label, r, tol_cm, indirect=False):
    if r["n_used"] < 4:
        return _check(f"alignment: {label}", "warn",
                      f"inconclusive: only {r['n_used']} of {r['n_measured']} windows gave a clear match", **r)
    text = (f"median offset {r['median_cm']:.1f} cm (east {r['median_dx_cm']:+.1f}, north {r['median_dy_cm']:+.1f}), "
            f"scatter {r['scatter_cm']:.1f} cm, over {r['n_used']} windows; tolerance {tol_cm} cm")
    if r["scatter_cm"] > tol_cm:
        # A real offset that varies across the flight: windows next to each other agree far better than the
        # windows as a whole. Noisy measurements do not: neighbours then differ by as much as the scatter.
        if r["p75_cm"] > tol_cm and r.get("neighbour_cm", np.inf) <= max(tol_cm, 0.5 * r["scatter_cm"]):
            return _check(f"alignment: {label}", "fail",
                          f"the offset changes across the flight, from {r['p10_cm']:.1f} to {r['p90_cm']:.1f} cm "
                          f"(10th to 90th percentile of {r['n_used']} windows; windows next to each other agree to "
                          f"{r['neighbour_cm']:.1f} cm); tolerance {tol_cm} cm" + (" (indirect measurement)" if indirect else ""), **r)
        return _check(f"alignment: {label}", "warn", "inconclusive: the windows disagree with each other. " + text, **r)
    ok = r["median_cm"] <= tol_cm
    return _check(f"alignment: {label}", "pass" if ok else "fail", text + (" (indirect measurement)" if indirect else ""), **r)


def check_alignment(case, n_windows=24, size_m=16.0, tol_cm=3.0, seed=1):
    """Are the multispectral bands in register with the pan?

    Three kinds of comparison are used, depending on what the delivery holds:
      * unsharpened bands against the pan, band by band (direct, precise);
      * sharpened bands against unsharpened bands, through NDVI and NDRE (direct, precise);
      * sharpened bands against the pan, through band ratios (indirect). Sharpening copies the pan's own
        detail and brightness into every band, so only the ratios between bands still carry the
        multispectral geometry, and they have to be matched to the pan's brightness. That works where
        vegetation, mud and water differ in brightness, and is reported as inconclusive where the
        windows disagree. It is used only when the unsharpened bands were not delivered.
    """
    pan, sh, nat = case["pan"], case.get("sharp"), case.get("native_ms")
    if nat and sh and nat["path"] == sh["path"]:
        nat = None
    if sh is None and nat is None:
        return [_check("alignment", "skipped", "no multispectral bands to compare")]
    out = []

    cache = {}

    def bands_at(src, cx, cy, s, g):
        """All five spectral bands of one window, read once and reused for every comparison."""
        key = (src["path"], cx, cy, s, g)
        if key not in cache:
            if len(cache) > 3:
                cache.pop(next(iter(cache)))
            cache[key] = read_window(src["path"], [src["bands"][b] for b in SPECTRAL], cx, cy, s, g)
        return cache[key]

    def band_fn(src, b):
        return lambda cx, cy, s, g: bands_at(src, cx, cy, s, g)[SPECTRAL.index(b)]

    def ratio_fn(src, a, b):
        def fn(cx, cy, s, g):
            x = bands_at(src, cx, cy, s, g)
            return _nd(x[SPECTRAL.index(a)], x[SPECTRAL.index(b)])
        return fn

    def pan_fn(cx, cy, s, g):
        return read_window(pan["path"], pan["band"], cx, cy, s, g)

    if nat:
        grid = max(2 * pan["res_cm"], nat["res_cm"]) / 100.0
        centers = pick_centers(pan["path"], pan["band"], [(nat["path"], nat["bands"]["Green"])], n=n_windows, size_m=size_m, seed=seed)
        if len(centers) < 4:
            return [_check("alignment", "fail", f"only {len(centers)} usable comparison windows were found")]
        for b, r in _measure_many(pan_fn, {b: band_fn(nat, b) for b in SPECTRAL}, centers, size_m, grid).items():
            out.append(_verdict(f"unsharpened {b} vs pan", r, tol_cm))
    if sh and nat:
        grid = nat["res_cm"] / 100.0
        centers = pick_centers(nat["path"], nat["bands"]["Green"], [(sh["path"], sh["bands"]["Green"])], n=n_windows, size_m=size_m, seed=seed + 1)
        for label, (a, b) in {"NDVI": ("NIR", "Red"), "NDRE": ("NIR", "Red edge")}.items():
            r = measure_offsets(ratio_fn(nat, a, b), ratio_fn(sh, a, b), centers, size_m=size_m, grid_m=grid)
            out.append(_verdict(f"sharpened vs unsharpened, {label}", r, tol_cm))
    elif sh:
        grid = 2 * pan["res_cm"] / 100.0
        centers = pick_centers(pan["path"], pan["band"], [(sh["path"], sh["bands"]["Green"])], n=n_windows, size_m=size_m, seed=seed)
        if len(centers) < 4:
            return [_check("alignment", "fail", f"only {len(centers)} usable comparison windows were found")]
        for label, (a, b) in {"NDVI (NIR, Red)": ("NIR", "Red"), "NDRE (NIR, Red edge)": ("NIR", "Red edge"),
                              "visible (Green, Blue)": ("Green", "Blue")}.items():
            r = measure_offsets(pan_fn, ratio_fn(sh, a, b), centers, size_m=size_m, grid_m=grid, method="ncc")
            out.append(_verdict(f"sharpened {label} vs pan", r, tol_cm, indirect=True))
    return out


def show_alignment(case, n=3, size_m=8.0, seed=5):
    """Draw pan edges (red) over band-ratio or band edges (cyan) at a few places. In register, the edges
    coincide and look white or gray; out of register, red and cyan fringes appear side by side."""
    import matplotlib.pyplot as plt
    pan = case["pan"]
    ms = case.get("sharp") or case.get("native_ms")
    grid = max(2 * pan["res_cm"], ms["res_cm"] if not case.get("sharp") else 0) / 100.0
    centers = pick_centers(pan["path"], pan["band"], [(ms["path"], ms["bands"]["Green"])], n=n, size_m=size_m, seed=seed)
    fig, ax = plt.subplots(1, max(len(centers), 1), figsize=(5.5 * max(len(centers), 1), 5.5), squeeze=False)
    for k, (cx, cy) in enumerate(centers):
        a = _edges(read_window(pan["path"], pan["band"], cx, cy, size_m, grid))
        x = read_window(ms["path"], [ms["bands"]["NIR"], ms["bands"]["Red"]], cx, cy, size_m, grid)
        b = _edges(_nd(x[0], x[1]))
        norm = lambda e: np.clip(e / (np.percentile(e, 99) + 1e-12), 0, 1)
        ax[0, k].imshow(np.dstack([norm(a), norm(b), norm(b)]))
        ax[0, k].set_title(f"({cx:.0f}, {cy:.0f})  red: pan edges, cyan: NDVI edges", fontsize=9)
        ax[0, k].axis("off")
    plt.tight_layout()
    plt.show()


def check_spectral(case, n_windows=24, size_m=8.0, warn_median=0.01, warn_p99=0.10, seed=2):
    """Do NDVI and NDRE from the sharpened bands agree with the unsharpened bands? Needs both."""
    sh, nat = case.get("sharp"), case.get("native_ms")
    if not sh or not nat or sh["path"] == nat["path"]:
        return [_check("spectral fidelity", "skipped",
                       "not verifiable: needs both sharpened and unsharpened multispectral bands in the delivery")]
    grid = nat["res_cm"] / 100.0
    centers = pick_centers(nat["path"], nat["bands"]["Green"], [(sh["path"], sh["bands"]["Green"])], n=n_windows, size_m=size_m, seed=seed)
    out = []
    for label, (a, b) in {"NDVI": ("NIR", "Red"), "NDRE": ("NIR", "Red edge")}.items():
        diffs = []
        for cx, cy in centers:
            s = read_window(sh["path"], [sh["bands"][a], sh["bands"][b]], cx, cy, size_m, grid, Resampling.average)
            n = read_window(nat["path"], [nat["bands"][a], nat["bands"][b]], cx, cy, size_m, grid, Resampling.cubic)
            d = np.abs(ndimage.gaussian_filter(np.nan_to_num(_nd(s[0], s[1])), 2) - ndimage.gaussian_filter(np.nan_to_num(_nd(n[0], n[1])), 2))
            diffs.append(d[8:-8, 8:-8].ravel())
        if not diffs:
            out.append(_check(f"spectral fidelity: {label}", "warn", "no usable comparison windows"))
            continue
        d = np.concatenate(diffs)
        med, p99 = float(np.median(d)), float(np.percentile(d, 99))
        out.append(_check(f"spectral fidelity: {label}", "pass" if med <= warn_median and p99 <= warn_p99 else "warn",
                          f"sharpened vs unsharpened {label}: median difference {med:.4f}, 99th percentile {p99:.4f} "
                          f"(flagged above {warn_median} and {warn_p99})", median=med, p99=p99))
    return out


def run_checks(inv, case, tol_cm=3.0, n_windows=24):
    """All checks that apply to this case. Returns a list of {name, status, detail, ...}."""
    if case["problems"] or not case["case"]:
        return []
    checks = check_layout(inv, case) + check_grids(inv, case)
    checks += check_alignment(case, n_windows=n_windows, tol_cm=tol_cm)
    checks += check_spectral(case, n_windows=n_windows)
    return checks


def decide(case, checks, accept_alignment=False):
    """Turn the case and the check results into what happens next.

    accept_alignment=True lets a sharpened delivery through when its alignment could not be measured
    conclusively (for use after looking at show_alignment). It never overrides a measured failure."""
    if case["problems"] or not case["case"]:
        return dict(status="blocked", next="Resolve the problems listed, then run the notebook again.",
                    why=list(case["problems"]))
    fails = [c for c in checks if c["status"] == "fail"]
    align_fail = [c for c in fails if c["name"].startswith("alignment")]
    if case["case"] in ("unsharpened", "upsampled"):
        al = [c for c in checks if c["name"].startswith("alignment")]
        note = ("The measured misalignment will be corrected there." if align_fail
                else "Alignment measured here is within tolerance; it is measured again there, block by block."
                if al and all(c["status"] == "pass" for c in al)
                else "Alignment could not be measured conclusively here; it is measured there, block by block.")
        return dict(status="needs_sharpening", why=[f"delivery is {case['case']}"] + [c["name"] + ": " + c["detail"] for c in align_fail],
                    next="Run 02_align_pansharpen on the unsharpened bands and the pan. " + note)
    if align_fail:
        return dict(status="misaligned", why=[c["name"] + ": " + c["detail"] for c in align_fail],
                    next="The sharpened bands are out of register with the pan, which cannot be repaired after sharpening. "
                         + ("Unsharpened bands were delivered too: run 02_align_pansharpen on those." if case.get("native_ms")
                            else "Ask for the unsharpened bands, or for a re-export from a single project."))
    if fails:
        return dict(status="blocked", why=[c["name"] + ": " + c["detail"] for c in fails], next="Resolve the failed checks.")
    al = [c for c in checks if c["name"].startswith("alignment")]
    if not any(c["status"] == "pass" for c in al) and not accept_alignment:
        return dict(status="needs_review", why=[c["name"] + ": " + c["detail"] for c in al],
                    next="Alignment could not be confirmed from this delivery. Ask for the unsharpened bands so it can be "
                         "measured directly, or look at show_alignment(case) and, if the edges coincide, call "
                         "decide(case, checks, accept_alignment=True).")
    return dict(status="ready", why=["sharpened delivery; no check failed"
                                     + (" (with warnings)" if any(c["status"] == "warn" for c in checks) else "")
                                     + ("; alignment accepted by hand" if accept_alignment and not any(c["status"] == "pass" for c in al) else "")],
                next="Write the working rasters (the cell that starts # STANDARDIZE), then go on to 03_labeling_package.")


# ---------------------------------------------------------------------------------------------
# standard outputs
# ---------------------------------------------------------------------------------------------
_GDAL_TYPE = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16", "float32": "Float32", "float64": "Float64"}


def _band_vrt(src_path, bands, names, vrt_path, nodata=None, scale=None):
    """Write a VRT that picks bands (in order) from src_path. scale=(lo, hi) rescales to 1..255 bytes."""
    with rasterio.open(src_path) as src:
        gt = src.transform
        nd = nodata if nodata is not None else src.nodata
        dtype = "Byte" if scale else _GDAL_TYPE[src.dtypes[0]]
        x = [f'<VRTDataset rasterXSize="{src.width}" rasterYSize="{src.height}">',
             f"<SRS>{escape(src.crs.to_wkt())}</SRS>" if src.crs else "",
             f"<GeoTransform>{gt.c!r}, {gt.a!r}, {gt.b!r}, {gt.f!r}, {gt.d!r}, {gt.e!r}</GeoTransform>"]
        for k, (b, name) in enumerate(zip(bands, names), 1):
            x.append(f'<VRTRasterBand dataType="{dtype}" band="{k}"><Description>{escape(name)}</Description>')
            if scale:
                lo, hi = scale
                x.append("<NoDataValue>0</NoDataValue><ComplexSource>"
                         f'<SourceFilename relativeToVRT="0">{escape(os.path.abspath(src_path))}</SourceFilename>'
                         f"<SourceBand>{b}</SourceBand>" + (f"<NODATA>{nd!r}</NODATA>" if nd is not None else "")
                         + f"<LUT>{lo!r}:3,{hi!r}:255</LUT></ComplexSource>")    # clamps: valid pixels never become 0
            else:
                x.append((f"<NoDataValue>{nd!r}</NoDataValue>" if nd is not None else "") + "<SimpleSource>"
                         f'<SourceFilename relativeToVRT="0">{escape(os.path.abspath(src_path))}</SourceFilename>'
                         f"<SourceBand>{b}</SourceBand></SimpleSource>")
            x.append("</VRTRasterBand>")
        x.append("</VRTDataset>")
    with open(vrt_path, "w") as fh:
        fh.write("\n".join(x))
    return vrt_path


def _to_cog(src_path, out_path, like=None, jpeg=False, nodata=None):
    """Copy a raster (usually a VRT) to a Cloud-Optimized GeoTIFF; resample onto like's grid if given.

    Band names travel with the copy. When resampling is needed it is done once, with cubic
    interpolation, into a temporary tiled file that is then copied to the final COG."""
    opts = dict(driver="COG", BIGTIFF="YES", NUM_THREADS="ALL_CPUS", BLOCKSIZE=512, OVERVIEW_RESAMPLING="AVERAGE")
    opts.update(dict(COMPRESS="JPEG", QUALITY=90) if jpeg else dict(COMPRESS="DEFLATE", PREDICTOR=2))
    tmp = out_path + ".part.tif"
    if like is None:
        with rasterio.open(src_path) as src:
            rasterio.shutil.copy(src, tmp, **opts)
    else:
        mid = out_path + ".warp.tif"
        with rasterio.open(src_path) as src, rasterio.open(like) as ref:
            names = src.descriptions
            nd = nodata if nodata is not None else src.nodata
            with WarpedVRT(src, resampling=Resampling.cubic, src_nodata=nd, nodata=nd, crs=ref.crs,
                           transform=ref.transform, width=ref.width, height=ref.height) as w:
                rasterio.shutil.copy(w, mid, driver="GTiff", TILED="YES", BLOCKXSIZE=512, BLOCKYSIZE=512,
                                     COMPRESS="DEFLATE", PREDICTOR=2, BIGTIFF="YES", NUM_THREADS="ALL_CPUS")
        with rasterio.open(mid, "r+") as d:
            d.descriptions = names
        with rasterio.open(mid) as src:
            rasterio.shutil.copy(src, tmp, **opts)
        os.remove(mid)
    os.replace(tmp, out_path)
    return out_path


def stretch_limits(path, bands, pct=(2, 98), n=30, probe=64, seed=0):
    """One shared (low, high) for a set of bands, from a sample of valid pixels."""
    xs, ys, ok = valid_nodes(path, bands[0], n=n)
    idx = np.argwhere(ok)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    vals = []
    with rasterio.open(path) as src:
        fill = _fill_values(src)
        for i, j in idx[:300]:
            r, c = src.index(xs[j], ys[i])
            a = src.read(list(bands), window=rasterio.windows.Window(max(0, c - probe // 2), max(0, r - probe // 2), probe, probe)).astype("float64")
            good = np.isfinite(a).all(0)
            for v in fill:
                good &= (a != v).all(0)
            vals.append(a[:, good].ravel())
    v = np.concatenate(vals) if vals else np.array([0.0, 1.0])
    return float(np.percentile(v, pct[0])), float(np.percentile(v, pct[1]))


def standardize(case, out_dir, prefix="", overwrite=False, work_dir=None):
    """Write the working rasters for a sharpened delivery that passed its checks.

    Produces, on the pan's pixel grid:
        {prefix}sharp_5band.tif    Blue, Green, Red, Red edge, NIR (named), lossless COG
        {prefix}pan.tif            the pan as a COG (written only if it was a band inside another file,
                                   stored in strips, or lacked overviews; otherwise the original is used)
        {prefix}labeling_rgb.tif   8-bit true color with one shared stretch, for labeling in QGIS
    Existing outputs are kept unless overwrite=True.

    Returns {"blocks": [{"id", "pan", "sharp_5band", "labeling_rgb"}], "rgb_stretch", "written_by"}.
    A delivery sharpened elsewhere is one block; 02_align_pansharpen writes one entry per survey block
    in the same form, so later notebooks treat both alike.
    """
    if case.get("sharp") is None:
        raise ValueError("standardize() is for sharpened deliveries; this one needs 02_align_pansharpen")
    os.makedirs(out_dir, exist_ok=True)
    work = work_dir or out_dir
    os.makedirs(work, exist_ok=True)
    sh, pan = case["sharp"], case["pan"]
    outs = {}

    pan_out = os.path.join(out_dir, f"{prefix}pan.tif")
    with rasterio.open(pan["path"]) as p:
        pan_ok = (not pan["internal"]) and p.block_shapes[0][1] < p.width and len(p.overviews(1)) > 0
    if pan_ok:
        outs["pan"] = pan["path"]
    else:
        if overwrite or not os.path.exists(pan_out):
            v = _band_vrt(pan["path"], [pan["band"]], [PAN], os.path.join(work, f"{prefix}pan_src.vrt"))
            _to_cog(v, pan_out)
        outs["pan"] = pan_out

    sharp_out = os.path.join(out_dir, f"{prefix}sharp_5band.tif")
    if overwrite or not os.path.exists(sharp_out):
        v = _band_vrt(sh["path"], [sh["bands"][b] for b in SPECTRAL], SPECTRAL, os.path.join(work, f"{prefix}sharp_src.vrt"))
        _to_cog(v, sharp_out, like=None if case.get("same_grid", True) else outs["pan"])
    outs["sharp_5band"] = sharp_out

    rgb_out = os.path.join(out_dir, f"{prefix}labeling_rgb.tif")
    if overwrite or not os.path.exists(rgb_out):
        lo, hi = stretch_limits(sharp_out, (3, 2, 1))
        v = _band_vrt(sharp_out, (3, 2, 1), ("Red", "Green", "Blue"), os.path.join(work, f"{prefix}rgb_src.vrt"), scale=(lo, hi))
        _to_cog(v, rgb_out, jpeg=True)
        outs["rgb_stretch"] = [lo, hi]
    outs["labeling_rgb"] = rgb_out
    stretch = outs.pop("rgb_stretch", None)
    if stretch is not None and np.isscalar(stretch[0]):
        stretch = [[float(stretch[0]), float(stretch[1])]] * 3          # per band, as 02_align_pansharpen records it
    with rasterio.open(outs["pan"]) as p:
        bounds = [round(v, 3) for v in p.bounds]
    return dict(blocks=[dict(id="all", bounds=bounds, **outs)], rgb_stretch=stretch, written_by="01_intake")


# ---------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------
def report(case, checks, decision):
    """Print a plain summary of what was found."""
    print("CASE:", case["case"] or "undetermined")
    for r in case["reasons"]:
        print("  -", r)
    for p in case["problems"]:
        print("  PROBLEM:", p)
    if checks:
        print("\nCHECKS:")
        mark = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL", "skipped": "skip"}
        for c in checks:
            print(f"  [{mark[c['status']]}] {c['name']}: {c['detail']}")
    print("\nDECISION:", decision["status"])
    for w in decision.get("why", []):
        print("  -", w)
    print("  next:", decision["next"])


def write_manifest(path, flight, inv, case, checks, decision, outputs=None, notes=None):
    """Save everything later notebooks need to know about this flight as JSON."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "points"}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    m = dict(flight=flight, written=datetime.datetime.now().isoformat(timespec="seconds"),
             case=case["case"], decision=decision, band_order=SPECTRAL,
             roles={k: case.get(k) for k in ("pan", "sharp", "native_ms", "dem")},
             detection=dict(reasons=case["reasons"], problems=case["problems"], detail=case.get("detail"),
                            overridden=case.get("overridden", [])),
             checks=checks, outputs=outputs or {}, notes=notes or {},
             inventory=[{k: v for k, v in i.items() if k != "bounds"} for i in inv])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(clean(m), fh, indent=2)
    return path


def read_manifest(path):
    with open(path) as fh:
        return json.load(fh)


def update_manifest(path, **fields):
    """Replace top-level entries of a manifest (used by later notebooks to record what they produced)."""
    m = read_manifest(path)
    m.update(fields)
    m["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(path, "w") as fh:
        json.dump(m, fh, indent=2)
    return m
