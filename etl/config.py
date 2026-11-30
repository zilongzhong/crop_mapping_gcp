from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("config/unet.yaml")


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def feature_names(data_cfg):
    return [f"{f}_{p}" for p in data_cfg["periods"] for f in data_cfg["features"]]


def expected_bands(data_cfg):
    return feature_names(data_cfg) + [data_cfg["label_band"]] + list(data_cfg.get("extra_bands", []))


def region_path(data_cfg, region):
    return Path(data_cfg["raw_dir"]) / data_cfg["file_pattern"].format(region=region)


def split_regions(cfg):
    """[(split, region), ...] in config order."""
    return [(s, r) for s, regions in cfg["split"].items() for r in regions]
