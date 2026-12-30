"""Things a notebook needs from the Colab runtime that the runtime may not have.

ensure_gdal() makes `from osgeo import gdal` work. Colab used to ship the GDAL Python package and, as of
December 2026, no longer does. Call it in the setup cell before anything imports osgeo.
"""
import importlib
import os
import shutil
import subprocess
import sys
import time

WHEELS = "https://girder.github.io/large_image_wheels"      # prebuilt GDAL wheels for Linux (Kitware / girder)


def _try_import():
    importlib.invalidate_caches()
    for name in [m for m in sys.modules if m == "osgeo" or m.startswith("osgeo.")]:
        del sys.modules[name]                                # forget a half-finished earlier attempt
    try:
        from osgeo import gdal
        return gdal.__version__
    except Exception as e:                                   # missing, or built for another Python
        return None


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ensure_gdal(verbose=True):
    """Install the GDAL Python package if it is missing. Returns the GDAL version in use.

    First choice is a prebuilt wheel (about half a minute). If that is not available, the package is built
    against the GDAL library on the machine (a few minutes). Either way it is needed once per runtime.
    """
    say = print if verbose else (lambda *a, **k: None)
    v = _try_import()
    if v:
        return v
    t0 = time.time()
    say("GDAL Python package not found in this runtime; installing it (once per runtime) ...")
    pip = [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps"]

    # 1. prebuilt wheel
    r1 = _run(pip + ["--only-binary=:all:", "--find-links", WHEELS, "GDAL"])
    v = _try_import() if r1.returncode == 0 else None
    if v:
        say(f"GDAL {v} installed from a prebuilt wheel in {time.time() - t0:.0f} s")
        return v

    # 2. build against the system library
    say("  no usable prebuilt wheel; building against the system GDAL library (a few minutes) ...")
    if shutil.which("gdal-config") is None:
        env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
        _run(["apt-get", "-qq", "update"], env=env)
        ra = _run(["apt-get", "-qq", "install", "-y", "--no-install-recommends", "libgdal-dev"], env=env)
        if shutil.which("gdal-config") is None:
            raise RuntimeError("could not install the GDAL library (apt-get install libgdal-dev):\n" + ra.stderr[-1500:])
    lib = _run(["gdal-config", "--version"]).stdout.strip()
    r2 = _run(pip + ["--ignore-installed", f"gdal=={lib}.*"])
    v = _try_import() if r2.returncode == 0 else None
    if v:
        say(f"GDAL {v} built and installed in {(time.time() - t0) / 60:.1f} min")
        return v
    raise RuntimeError(
        "The GDAL Python package could not be installed.\n"
        f"--- prebuilt wheel ({WHEELS}):\n{(r1.stderr or r1.stdout)[-1200:]}\n"
        f"--- build against GDAL {lib}:\n{(r2.stderr or r2.stdout)[-2500:]}")
