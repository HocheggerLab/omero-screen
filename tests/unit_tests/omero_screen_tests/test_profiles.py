"""Profiles in the user config: one per OMERO server, with its own data paths."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from omero_screen import config, settings, setup_cli

SUSSEX = {"site": "sussex", "omero": {"username": "ab123"}}
LOCAL = {"site": "local", "omero": {"username": "root"}}


def test_a_flat_config_is_one_profile_named_after_its_site() -> None:
    settings.write_user_config(SUSSEX)
    user_config = settings.read_profiles()
    assert list(user_config.profiles) == ["sussex"]
    assert not user_config.profiled
    cfg = settings.load()
    assert cfg.profile is None  # nothing changes for a one-server user
    assert cfg.get("paths", "cache") is None


def test_adding_a_profile_keeps_the_first_ones_data_where_it_was() -> None:
    settings.write_user_config(SUSSEX)
    settings.save_profile("local", LOCAL)
    cfg = settings.load()
    assert cfg.profile == "sussex"
    assert cfg.profiles == ["sussex", "local"]
    assert cfg.get("paths", "cache") == settings.DEFAULT_CACHE
    assert cfg.get("paths", "cellview_db") == settings.DEFAULT_CELLVIEW_DB


def test_a_profile_without_paths_gets_its_own_cache_and_database() -> None:
    settings.save_profile("sussex", SUSSEX)
    settings.save_profile("local", LOCAL)
    local = settings.load(profile="local")
    assert local.get("paths", "cache") == "~/omero-cache/local"
    assert local.get("paths", "cellview_db") == "~/.cellview/local.duckdb"
    assert local.get("omero", "host") == "localhost"


def test_shared_tables_apply_to_every_profile() -> None:
    settings.write_user_config(
        {
            "default": "sussex",
            "env": {"OMERO_SCREEN_LOG_LEVEL": "DEBUG"},
            "profiles": {"sussex": SUSSEX, "local": LOCAL},
        }
    )
    for name in ("sussex", "local"):
        cfg = settings.load(profile=name)
        assert cfg.section("env") == {"OMERO_SCREEN_LOG_LEVEL": "DEBUG"}


def test_the_profile_is_flag_then_environment_then_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.save_profile("sussex", SUSSEX)
    settings.save_profile("local", LOCAL)
    assert settings.load().profile == "sussex"
    monkeypatch.setenv(settings.PROFILE_ENV, "local")
    assert settings.load().profile == "local"
    assert settings.load(profile="sussex").profile == "sussex"


def test_an_unknown_profile_names_the_ones_there_are() -> None:
    settings.save_profile("sussex", SUSSEX)
    with pytest.raises(settings.ConfigError, match="sussex"):
        settings.load(profile="nope")


def test_apply_leaves_the_profile_variable_to_the_user() -> None:
    """Only an explicit choice is exported (by switch_profile); else
    `profiles` and `use` could not tell a shell setting from the default."""
    settings.save_profile("sussex", SUSSEX)
    environ: dict[str, str] = {}
    settings.apply(environ=environ)
    assert settings.PROFILE_ENV not in environ
    assert environ["HOST"] == "ome2.hpc.sussex.ac.uk"


def test_switch_profile_replaces_what_the_config_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.save_profile("sussex", SUSSEX)
    settings.save_profile("local", LOCAL)
    # A copy, so nothing switch_profile sets leaks into other tests.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("HOST", "USERNAME", "DATABASE_PATH", "OMERO_SCREEN_CACHE_PATH",
                "OMERO_PORT", settings.PROFILE_ENV):
        os.environ.pop(var, None)
    monkeypatch.setattr(config, "_PROFILE_APPLIED", {})
    monkeypatch.setenv("OMERO_SCREEN_LOG_LEVEL", "WARNING")  # the shell's
    config._apply_user_settings()
    assert os.environ["HOST"] == "ome2.hpc.sussex.ac.uk"
    config.switch_profile("local")
    assert os.environ["HOST"] == "localhost"
    assert os.environ["USERNAME"] == "root"
    assert os.environ["DATABASE_PATH"] == str(
        Path("~/.cellview/local.duckdb").expanduser()
    )
    assert os.environ[settings.PROFILE_ENV] == "local"
    assert os.environ["OMERO_SCREEN_LOG_LEVEL"] == "WARNING"


def test_use_switches_the_default() -> None:
    settings.save_profile("sussex", SUSSEX)
    settings.save_profile("local", LOCAL)
    runner = CliRunner()
    result = runner.invoke(setup_cli.cli, ["use", "local"])
    assert result.exit_code == 0, result.output
    assert settings.read_profiles().default == "local"
    listing = runner.invoke(setup_cli.cli, ["profiles"]).output
    assert "* local" in listing and "localhost" in listing
    assert "  sussex" in listing
    assert listing.count("ome2.hpc.sussex.ac.uk") == 1


def test_use_refuses_an_unknown_profile() -> None:
    settings.save_profile("sussex", SUSSEX)
    result = CliRunner().invoke(setup_cli.cli, ["use", "nope"])
    assert result.exit_code == 1
    assert "No profile 'nope'" in result.output


def test_setup_profile_adds_a_server_and_keeps_the_others(
    tmp_path: Path,
) -> None:
    settings.write_user_config(SUSSEX)
    pw = tmp_path / "pw"
    pw.write_text("s3cret")
    pw.chmod(0o600)
    result = CliRunner().invoke(
        setup_cli.cli,
        [
            "setup", "--profile", "lab2", "--site", "none",
            "--host", "omero.lab2.org", "--username", "cd456",
            "--password-file", str(pw), "--no-verify",
        ],
    )
    assert result.exit_code == 0, result.output
    assert settings.load().get("omero", "username") == "ab123"
    lab2 = settings.load(profile="lab2")
    assert lab2.get("omero", "host") == "omero.lab2.org"
    assert lab2.get("paths", "cellview_db") == "~/.cellview/lab2.duckdb"
