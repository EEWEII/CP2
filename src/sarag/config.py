"""YAML experiment configs and run directories.

A run directory is ``<results_root>/<run_id>/``. Its ``config.yaml`` holds the
resolved config (file contents plus overrides) and a reserved ``run`` block with
the run id, creation time, config hash and git state, so every result can be
traced back to the exact settings that produced it.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

RUN_KEY = "run"
CONFIG_FILENAME = "config.yaml"


class ConfigError(ValueError):
    """Raised for missing, malformed, or invalid experiment configs."""


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config and apply dotted-key overrides, e.g. ``{"retrieval.budget": 500}``."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config {path} must be a mapping at the top level")
    if RUN_KEY in data:
        raise ConfigError(f"'{RUN_KEY}' is reserved for run metadata and cannot be set in {path}")
    for key, value in (overrides or {}).items():
        _set_dotted(data, key, value)
    return data


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """Parse CLI-style ``key.sub=value`` strings; values are read as YAML scalars."""
    result: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"Override must look like 'key.sub=value', got {item!r}")
        result[key.strip()] = yaml.safe_load(raw) if raw.strip() else None
    return result


def config_hash(config: Mapping[str, Any]) -> str:
    """Short, stable hash of a config (key order does not matter)."""
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def create_run_dir(
    config: Mapping[str, Any],
    results_root: str | Path = "results",
    name: str | None = None,
    now: dt.datetime | None = None,
) -> Path:
    """Create a new run directory and write the resolved config to ``config.yaml``.

    The run id is ``<YYYYmmdd-HHMMSS>_<name>_<config hash>``; a numeric suffix is
    added if that directory already exists. ``name`` defaults to ``config["name"]``.
    """
    if RUN_KEY in config:
        raise ConfigError(f"'{RUN_KEY}' is reserved for run metadata")
    now = now or dt.datetime.now().astimezone()
    digest = config_hash(config)
    slug = _slugify(name or str(config.get("name") or "run"))
    base_id = f"{now:%Y%m%d-%H%M%S}_{slug}_{digest}"

    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    run_id, suffix = base_id, 1
    while True:
        run_dir = results_root / run_id
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            suffix += 1
            run_id = f"{base_id}-{suffix}"

    resolved = copy.deepcopy(dict(config))
    resolved[RUN_KEY] = {
        "id": run_id,
        "created_at": now.isoformat(timespec="seconds"),
        "config_hash": digest,
        **_git_state(),
    }
    with (run_dir / CONFIG_FILENAME).open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
    return run_dir


def _set_dotted(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if not all(parts):
        raise ConfigError(f"Invalid override key {dotted_key!r}")
    if parts[0] == RUN_KEY:
        raise ConfigError(f"'{RUN_KEY}' is reserved for run metadata")
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot override {dotted_key!r}: {part!r} is not a mapping")
        node = child
    node[parts[-1]] = value


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9.+-]+", "-", text).strip("-")
    return slug or "run"


def _git_state() -> dict[str, Any]:
    """Current commit and whether the working tree has uncommitted changes (None if unknown)."""
    cwd = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain") if commit else None
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}
