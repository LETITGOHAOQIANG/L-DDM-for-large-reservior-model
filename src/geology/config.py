"""
Typed views over the yaml files (same pattern as the C-PINO / SGS packages).

Every entry point reads runs/<wd>/config/<name>, copied from config/<name> on the
first call of a working_dir, so a working_dir keeps the settings it was made with.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml


class _NS:
    def __init__(self, d):
        self.__dict__.update(d or {})

    def get(self, k, default=None):
        return self.__dict__.get(k, default)

    def as_dict(self):
        return dict(self.__dict__)


def run_config(working_dir, name, config_dir="config"):
    """Path of runs/<wd>/config/<name>; copied from <config_dir>/<name> on the first call."""
    dst = Path("runs") / working_dir / "config" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(config_dir) / name, dst)
    return dst


def load_yaml(working_dir, name, config_dir="config"):
    with open(run_config(working_dir, name, config_dir), encoding="utf-8") as f:
        return yaml.safe_load(f)


class GeologyConfig:
    def __init__(self, config_path, working_dir=None):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.raw = cfg
        self.grid = _NS(cfg["grid"])
        self.porosity = _NS(cfg["porosity"])
        self.perm = _NS(cfg["perm"])
        self.variogram = dict(cfg["variogram"])
        self.variogram_prior = {k: list(v) for k, v in (cfg.get("variogram_prior") or {}).items()}
        if working_dir is not None:
            self.working_dir = Path(working_dir).resolve()
            self.working_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cell_volume(self):
        g = self.grid
        return g.dx_m * g.dy_m * g.dz_m
