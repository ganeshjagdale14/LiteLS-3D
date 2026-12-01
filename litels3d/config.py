"""Loading the YAML configuration, with dotted command-line overrides."""
import argparse
import copy
import os

import yaml

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "litels3d.yaml")


class Config(dict):
    """A dict whose keys can also be read as attributes: cfg.training.lr == cfg["training"]["lr"]."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(obj):
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _set(cfg, dotted, raw_value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node:
            raise KeyError(f"unknown config key '{dotted}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key '{dotted}'")
    node[keys[-1]] = _wrap(yaml.safe_load(raw_value))


def load_config(path=None, overrides=()):
    """Reads the YAML file and applies overrides given as 'section.key=value' strings."""
    with open(path or DEFAULT_CONFIG) as f:
        cfg = _wrap(yaml.safe_load(f))
    for item in overrides or ():
        key, _, value = item.partition("=")
        _set(cfg, key.strip(), value)
    return cfg


def add_config_args(parser: argparse.ArgumentParser):
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML configuration file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. --set data.root=/data/GLI training.epochs=10")
    return parser


def from_args(args):
    return load_config(args.config, args.set)


def copy_config(cfg):
    return _wrap(copy.deepcopy(dict(cfg)))
