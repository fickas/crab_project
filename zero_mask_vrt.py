"""Treat exact-zero pixels as no-data too, without rewriting the raster.

Wraps a GeoTIFF in a VRT whose lookup table maps 0 -> nodata (default 65535) and leaves
every other value unchanged; the VRT also declares that nodata value. The VRT is a tiny text
file that references the .tif by RELATIVE path, so keep it in the same folder as the .tif
(it then works both in /content and on Drive).
"""
from pathlib import Path
from osgeo import gdal

gdal.UseExceptions()


def zero_to_nodata_vrt(src_tif, nodata=65535, vrt_path=None):
    src_tif = Path(src_tif)
    vrt_path = Path(vrt_path) if vrt_path else src_tif.with_suffix(".nodata.vrt")
    gdal.Translate(str(vrt_path), str(src_tif), format="VRT", noData=nodata)
    xml = vrt_path.read_text()
    lut = f"<LUT>0:{nodata},1:1,{nodata}:{nodata}</LUT>"   # 0 -> nodata; 1..nodata identity
    n = xml.count("<SimpleSource")
    xml = xml.replace("<SimpleSource>", "<ComplexSource>")
    xml = xml.replace("</SimpleSource>", f"  {lut}\n    </ComplexSource>")
    assert n > 0 and xml.count("<LUT>") == n, "unexpected VRT layout"
    vrt_path.write_text(xml)
    print(f"wrote {vrt_path} ({n} bands, 0 -> {nodata})")
    return str(vrt_path)
