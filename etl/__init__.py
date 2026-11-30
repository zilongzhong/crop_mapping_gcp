"""ETL for crop-mapping rasters: extract (read GeoTIFF), transform (clean labels,
cut chips), load (write .npy splits + normalisation stats)."""
import importlib.util
import os

# pip wheels of rasterio bundle their own PROJ database. If PROJ_DATA/PROJ_LIB
# point at a different (e.g. conda) PROJ install, CRS lookups silently fail and
# EPSG:5070 is read as LOCAL_CS. Point PROJ at the wheel's data before rasterio loads.
_spec = importlib.util.find_spec("rasterio")
if _spec and _spec.origin:
    _proj = os.path.join(os.path.dirname(_spec.origin), "proj_data")
    if os.path.isdir(_proj):
        os.environ["PROJ_DATA"] = _proj
        os.environ.pop("PROJ_LIB", None)
