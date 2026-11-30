"""Configuration and repository-relative paths for MRER."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def load_config(dataset, path=None):
    path = Path(path).resolve() if path else ROOT / 'configs' / f'{dataset}.yaml'
    with path.open(encoding='utf-8') as handle:
        config = Config(yaml.safe_load(handle))
    if config.dataset_name != dataset:
        raise ValueError(f'Config dataset {config.dataset_name!r} does not match {dataset!r}')
    return config


def absolute_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()
