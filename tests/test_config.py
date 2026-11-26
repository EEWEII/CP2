import datetime as dt
from pathlib import Path

import pytest
import yaml

from sarag.config import (
    CONFIG_FILENAME,
    ConfigError,
    config_hash,
    create_run_dir,
    load_config,
    parse_overrides,
)

SAMPLE = Path(__file__).parent / "fixtures" / "sample_config.yaml"
FIXED_NOW = dt.datetime(2026, 11, 26, 12, 30, 0, tzinfo=dt.timezone.utc)


def test_load_sample_config():
    config = load_config(SAMPLE)
    assert config["split"] == "validation"
    assert config["chunking"] == {"strategy": "F", "params": {"size": 256, "overlap": 50}}
    assert config["retrieval"]["budget"] == 1000


def test_overrides_are_applied():
    config = load_config(
        SAMPLE, overrides={"retrieval.budget": 500, "chunking.params.size": 128, "new.key": "x"}
    )
    assert config["retrieval"]["budget"] == 500
    assert config["chunking"]["params"] == {"size": 128, "overlap": 50}
    assert config["new"] == {"key": "x"}


def test_parse_overrides_reads_yaml_scalars():
    assert parse_overrides(["retrieval.budget=500", "tuning=true", "chunking.strategy=SEC+H"]) == {
        "retrieval.budget": 500,
        "tuning": True,
        "chunking.strategy": "SEC+H",
    }
    with pytest.raises(ConfigError):
        parse_overrides(["no-equals-sign"])


def test_missing_and_invalid_configs(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)
    reserved = tmp_path / "reserved.yaml"
    reserved.write_text("run: {id: x}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="reserved"):
        load_config(reserved)


def test_override_through_non_mapping_fails():
    with pytest.raises(ConfigError):
        load_config(SAMPLE, overrides={"split.sub": 1})


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": {"c": 2}}) == config_hash({"b": {"c": 2}, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_create_run_dir_writes_resolved_config(tmp_path):
    config = load_config(SAMPLE, overrides={"retrieval.budget": 2000})
    run_dir = create_run_dir(config, results_root=tmp_path / "results", now=FIXED_NOW)

    assert run_dir.parent == tmp_path / "results"
    assert run_dir.name == f"20261126-123000_F-dense-B1000_{config_hash(config)}"
    saved = yaml.safe_load((run_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))

    run_meta = saved.pop("run")
    assert saved == config  # resolved config, including the override
    assert saved["retrieval"]["budget"] == 2000
    assert run_meta["id"] == run_dir.name
    assert run_meta["created_at"] == "2026-11-26T12:30:00+00:00"
    assert run_meta["config_hash"] == config_hash(config)
    assert {"git_commit", "git_dirty"} <= run_meta.keys()


def test_create_run_dir_never_reuses_a_directory(tmp_path):
    config = load_config(SAMPLE)
    first = create_run_dir(config, results_root=tmp_path, now=FIXED_NOW)
    second = create_run_dir(config, results_root=tmp_path, now=FIXED_NOW)
    assert first != second
    assert second.name == first.name + "-2"
    assert (second / CONFIG_FILENAME).is_file()


def test_create_run_dir_does_not_mutate_config(tmp_path):
    config = load_config(SAMPLE)
    before = yaml.safe_dump(config)
    create_run_dir(config, results_root=tmp_path, name="custom name", now=FIXED_NOW)
    assert yaml.safe_dump(config) == before
    assert "run" not in config
