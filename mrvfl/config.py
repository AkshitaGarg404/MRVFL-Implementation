"""Load every parameter from `mrvfl.env` (see that file for meaning and source).

Priority (highest first):  --set KEY=VALUE  >  environment variable  >  mrvfl.env

Values are converted automatically:
    "20" -> 20,  "0.01" -> 0.01,  "true" -> True,  "10,30" -> [10, 30],  "cnn2" -> "cnn2"

Usage:
    cfg = load_config()                 # reads ./mrvfl.env
    cfg.BATCH_SIZE                      # -> 64
    cfg2 = cfg.replace(ROUNDS=5)        # copy with changes (used by experiment scripts)
"""

import os
from pathlib import Path

DEFAULT_ENV = Path(__file__).resolve().parent.parent / "mrvfl.env"


def _parse_scalar(text: str):
    t = text.strip()
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    for cast in (int, float):
        try:
            return cast(t)
        except ValueError:
            pass
    return t


def parse_value(text: str):
    """Comma-separated values become lists; everything else a scalar."""
    if "," in text:
        return [_parse_scalar(p) for p in text.split(",") if p.strip()]
    return _parse_scalar(text)


class Config:
    """Read-only bag of parameters with attribute access (cfg.ROUNDS)."""

    def __init__(self, values: dict):
        self.__dict__["_values"] = dict(values)

    def __getattr__(self, key):
        try:
            return self._values[key]
        except KeyError:
            raise AttributeError(f"'{key}' is not defined in mrvfl.env") from None

    def __setattr__(self, key, value):
        raise AttributeError("Config is read-only; use cfg.replace(KEY=value)")

    def replace(self, **changes) -> "Config":
        unknown = set(changes) - set(self._values)
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        return Config({**self._values, **changes})

    def get(self, key, default=None):
        return self._values.get(key, default)

    def as_dict(self) -> dict:
        return dict(self._values)


def read_env_file(path) -> dict:
    values = {}
    for line_no, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()   # drop comments
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{line_no}: expected KEY=VALUE, got {raw!r}")
        key, value = line.split("=", 1)
        values[key.strip()] = parse_value(value)
    return values


def load_config(path=DEFAULT_ENV, overrides: list = None) -> Config:
    """Read the env file, then apply environment variables and `KEY=VALUE` overrides."""
    values = read_env_file(path)
    for key in values:                        # environment variables win over the file
        if key in os.environ:
            values[key] = parse_value(os.environ[key])
    for item in overrides or []:              # --set KEY=VALUE wins over everything
        key, value = item.split("=", 1)
        if key not in values:
            raise KeyError(f"--set {key}: not defined in {path}")
        values[key] = parse_value(value)
    return Config(values)


def as_list(value) -> list:
    """A one-element setting like SEEDS=0 is parsed as a scalar; this makes it a list."""
    return value if isinstance(value, list) else [value]
