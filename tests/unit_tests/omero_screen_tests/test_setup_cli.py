"""``omero-screen setup | doctor | config show``."""

import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from omero_screen import settings, setup_cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_setup_writes_a_password_file_not_the_keychain(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    import keyring

    monkeypatch.setattr(setup_cli, "_try_login", lambda *a: "lab")
    monkeypatch.setattr(settings, "on_cluster", lambda: False)
    monkeypatch.delenv("PASSWORD", raising=False)  # set in CI; would win
    result = runner.invoke(
        setup_cli.cli,
        ["setup", "--site", "sussex", "--username", "ab123"],
        input="s3cret\n",
    )
    assert result.exit_code == 0, result.output
    text = settings.user_config_path().read_text()
    assert "s3cret" not in text and 'site = "sussex"' in text
    assert "host" not in text  # the site profile provides it
    pw = settings.default_password_file()
    assert pw.read_text() == "s3cret"
    assert pw.stat().st_mode & 0o777 == 0o600
    assert settings.load().get("omero", "password_file") == str(pw)
    account = "ab123@ome2.hpc.sussex.ac.uk"
    assert keyring.get_password(settings.KEYRING_SERVICE, account) is None
    assert settings.get_password("ab123", "ome2.hpc.sussex.ac.uk") == "s3cret"


def test_setup_with_a_password_file(runner: CliRunner, tmp_path: Path) -> None:
    pw = tmp_path / "pw"
    pw.write_text("s3cret")
    pw.chmod(0o600)
    result = runner.invoke(
        setup_cli.cli,
        [
            "setup",
            "--site",
            "none",
            "--host",
            "omero.lab.org",
            "--username",
            "ab123",
            "--password-file",
            str(pw),
            "--no-verify",
        ],
    )
    assert result.exit_code == 0, result.output
    cfg = settings.load()
    assert cfg.get("omero", "host") == "omero.lab.org"
    assert cfg.get("omero", "password_file") == str(pw)


def test_doctor_fails_without_a_login(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("HOST", "USERNAME", "PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    result = runner.invoke(setup_cli.cli, ["doctor", "--offline"])
    assert result.exit_code == setup_cli.DOCTOR_FAILED
    assert "omero-screen setup" in result.output


def test_config_show_masks_the_password(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PASSWORD", "s3cret")
    result = runner.invoke(setup_cli.cli, ["config", "show"])
    assert result.exit_code == 0
    assert "s3cret" not in result.output
    assert "PASSWORD environment variable" in result.output


def _site_with_models(tmp_path: Path, files: dict[str, bytes]) -> Path:
    """A site profile whose model set downloads from a local folder."""
    import hashlib

    store = tmp_path / "store"
    store.mkdir()
    for name, data in files.items():
        (store / name).write_bytes(data)
    sums = "\n".join(
        f'{name} = "{hashlib.sha256(data).hexdigest()}"'
        for name, data in files.items()
    )
    site = tmp_path / "site.toml"
    site.write_text(
        "[segmentation.model_sets.lab]\n"
        f'url = "file://{store}/{{name}}"\n'
        "[segmentation.model_sets.lab.models]\n"
        'nuclei = "Nuc"\n'
        "[segmentation.model_sets.lab.sha256]\n" + sums + "\n"
    )
    settings.write_user_config({"site": str(site)})
    return store


def test_models_pull_downloads_and_verifies(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _site_with_models(tmp_path, {"Nuc": b"weights"})
    target = tmp_path / "models"
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(target))

    result = runner.invoke(setup_cli.cli, ["models", "pull", "lab"])
    assert result.exit_code == 0, result.output
    assert (target / "Nuc").read_bytes() == b"weights"

    again = runner.invoke(setup_cli.cli, ["models", "pull", "lab"])
    assert "ok      Nuc" in again.output


def test_models_pull_rejects_a_bad_checksum(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _site_with_models(tmp_path, {"Nuc": b"weights"})
    (store / "Nuc").write_bytes(b"tampered")
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
    result = runner.invoke(setup_cli.cli, ["models", "pull", "lab"])
    assert result.exit_code != 0
    assert "Checksum mismatch" in result.output
    assert not (tmp_path / "models" / "Nuc").exists()


def test_model_set_selects_the_site_models(tmp_path: Path) -> None:
    """[segmentation] model_set fills MODEL_DICT from the site profile."""
    from omero_screen import _overrides_from_settings

    settings.write_user_config(
        {"site": "sussex", "segmentation": {"model_set": "hocheggerlab"}}
    )
    models = _overrides_from_settings()["MODEL_DICT"]
    assert models["nuclei"] == "Nuclei_Hoechst"


def test_unknown_model_set_is_an_error() -> None:
    from omero_screen import _overrides_from_settings

    settings.write_user_config(
        {"site": "sussex", "segmentation": {"model_set": "nope"}}
    )
    with pytest.raises(ValueError, match="hocheggerlab"):
        _overrides_from_settings()


def test_publish_needs_the_sidecar(runner: CliRunner, tmp_path: Path) -> None:
    pt = tmp_path / "m_c2_l2.pt"
    pt.write_bytes(b"x")
    result = runner.invoke(setup_cli.cli, ["models", "publish", str(pt)])
    assert result.exit_code != 0
    assert ".json" in result.output


def test_version_flags() -> None:
    """``--version`` works on the pipeline and cellclass CLIs (#26)."""
    from importlib.metadata import version

    from bin.run_omero_screen import cli as pipeline
    from cellclass.cli import cli as cellclass

    runner = CliRunner()
    out = runner.invoke(pipeline, ["--version"])
    assert out.exit_code == 0 and version("omero-screen") in out.output
    out = runner.invoke(cellclass, ["--version"])
    assert out.exit_code == 0 and version("cellclass") in out.output


def test_models_pull_stock(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from omero_screen import stock_models

    server = tmp_path / "server"
    server.mkdir()
    (server / "m").write_bytes(b"weights")
    monkeypatch.setattr(
        stock_models,
        "MIRRORED_SHA256",
        {"m": hashlib.sha256(b"weights").hexdigest()},
    )
    monkeypatch.setattr(
        stock_models, "sources", lambda name: [(server / name).as_uri()]
    )
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
    result = runner.invoke(setup_cli.cli, ["models", "pull", "stock"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "m").read_bytes() == b"weights"


def test_self_update_refuses_a_source_checkout(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(setup_cli.install, "find", lambda: None)
    result = runner.invoke(setup_cli.cli, ["self", "update"])
    assert result.exit_code != 0
    assert "git pull" in result.output


def test_self_update_check_reports_a_newer_release(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omero_screen import install

    found = install.Install(home=tmp_path, bin_dir=tmp_path)
    monkeypatch.setattr(setup_cli.install, "find", lambda: found)
    monkeypatch.setattr(
        setup_cli.install, "latest_version", lambda *a, **k: "99.0.0"
    )
    result = runner.invoke(setup_cli.cli, ["self", "update", "--check"])
    assert result.exit_code == 0, result.output
    assert "Update available: 99.0.0" in result.output


def _fake_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, channel: str
) -> list[dict[str, str]]:
    """An install on ``channel`` at 0.11.0b1; records the installer's env."""
    from omero_screen import install

    found = install.Install(home=tmp_path, bin_dir=tmp_path, channel=channel)
    monkeypatch.setattr(setup_cli.install, "find", lambda: found)
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "0.11.0b1")
    latest = {"stable": "0.10.11", "beta": "0.11.0b2"}
    monkeypatch.setattr(
        setup_cli.install,
        "latest_version",
        lambda channel="stable", **_: latest[channel],
    )
    monkeypatch.setattr(
        setup_cli.install, "download_installer", lambda dest: dest
    )
    runs: list[dict[str, str]] = []

    def fake_run(args: list[str], env: dict[str, str], check: bool):
        runs.append(env)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return runs


def test_self_update_stays_on_the_beta_channel(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = _fake_update(monkeypatch, tmp_path, "beta")
    result = runner.invoke(setup_cli.cli, ["self", "update"])
    assert result.exit_code == 0, result.output
    assert runs[0]["OMERO_SCREEN_VERSION"] == "omero-screen-v0.11.0b2"
    assert runs[0]["OMERO_SCREEN_CHANNEL"] == "beta"


def test_switching_to_stable_from_a_newer_beta_is_a_rollback(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = _fake_update(monkeypatch, tmp_path, "beta")
    result = runner.invoke(
        setup_cli.cli, ["self", "update", "--channel", "stable"]
    )
    assert result.exit_code == 0, result.output
    assert "rollback" in result.output
    assert runs[0]["OMERO_SCREEN_VERSION"] == "omero-screen-v0.10.11"
    assert runs[0]["OMERO_SCREEN_CHANNEL"] == "stable"


def test_a_stable_install_ahead_of_stable_is_up_to_date(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = _fake_update(monkeypatch, tmp_path, "stable")
    result = runner.invoke(setup_cli.cli, ["self", "update"])
    assert result.exit_code == 0, result.output
    assert "Up to date" in result.output and not runs


def test_pinning_a_beta_version_joins_the_beta_channel(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = _fake_update(monkeypatch, tmp_path, "stable")
    result = runner.invoke(
        setup_cli.cli, ["self", "update", "--version", "0.11.0b2"]
    )
    assert result.exit_code == 0, result.output
    assert runs[0]["OMERO_SCREEN_CHANNEL"] == "beta"


def test_self_uninstall_asks_first(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omero_screen import install

    found = install.Install(home=tmp_path, bin_dir=tmp_path)
    monkeypatch.setattr(setup_cli.install, "find", lambda: found)
    ran = []
    monkeypatch.setattr(setup_cli.os, "execvpe", lambda *a: ran.append(a))
    result = runner.invoke(setup_cli.cli, ["self", "uninstall"], input="n\n")
    assert result.exit_code != 0 and not ran


def test_setup_on_a_cluster_asks_for_the_cache_in_the_work_dir(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(setup_cli, "_try_login", lambda *a: "lab")
    monkeypatch.setattr(settings, "on_cluster", lambda: True)
    work = tmp_path / "lustre" / "grp" / "me"
    work.mkdir(parents=True)
    site = tmp_path / "site.toml"
    site.write_text(
        '[omero]\nhost = "omero.lab.org"\n[cluster]\n'
        f'work_dirs = ["{tmp_path}/lustre/*/{{user}}"]\n'
    )
    monkeypatch.setattr(setup_cli.getpass, "getuser", lambda: "me")
    result = runner.invoke(
        setup_cli.cli,
        ["setup", "--site", str(site), "--username", "ab123"],
        input="s3cret\n\n",  # password, then accept the suggested cache
    )
    assert result.exit_code == 0, result.output
    assert settings.load().get("paths", "cache") == str(work / "omero-cache")


def test_setup_keeps_settings_it_does_not_ask_about(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(setup_cli, "_try_login", lambda *a: "lab")
    monkeypatch.setattr(settings, "on_cluster", lambda: False)
    settings.user_config_path().parent.mkdir(parents=True, exist_ok=True)
    settings.user_config_path().write_text(
        'site = "sussex"\n[omero]\nusername = "old"\ngroup = "lab"\n'
        '[paths]\ncache = "/work/cache"\n'
        '[segmentation]\nmodel_set = "hocheggerlab"\n'
        "[stitching.calibrations.10x]\noverlap_x = 8\n"
    )
    result = runner.invoke(
        setup_cli.cli,
        ["setup", "--site", "sussex", "--username", "ab123"],
        input="s3cret\n",
    )
    assert result.exit_code == 0, result.output
    cfg = settings.read_user_config()
    assert cfg["omero"]["username"] == "ab123"
    assert cfg["omero"]["group"] == "lab"
    assert cfg["paths"]["cache"] == "/work/cache"
    assert cfg["segmentation"]["model_set"] == "hocheggerlab"
    assert cfg["stitching"]["calibrations"]["10x"]["overlap_x"] == 8


def test_doctor_warns_about_a_password_left_in_the_keychain(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    import keyring

    # CI sets HOST/USERNAME/PASSWORD, which win over any config: set our own.
    monkeypatch.delenv("PASSWORD", raising=False)
    monkeypatch.setenv("HOST", "ome2.hpc.sussex.ac.uk")
    monkeypatch.setenv("USERNAME", "ab123")
    keyring.set_password(
        settings.KEYRING_SERVICE, "ab123@ome2.hpc.sussex.ac.uk", "old"
    )
    result = runner.invoke(setup_cli.cli, ["doctor", "--offline"])
    assert "[WARN] Password: in the system keychain" in result.output
    assert "moves it to a file" in result.output


def test_doctor_reports_missing_training_tools_as_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        setup_cli, "_module", lambda name: name not in ("cellclass", "wandb")
    )
    check = setup_cli._check_training()
    assert not check.ok and not check.required
    assert "cellclass, wandb" in check.detail
    assert "--no-training" in check.fix


def _models_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    models: dict[str, str],
    *present: str,
) -> setup_cli.Check:
    """The models-in-use check on a cluster, with ``present`` downloaded."""
    from omero_screen import default_config

    monkeypatch.setattr(settings, "on_cluster", lambda: True)
    monkeypatch.setattr(default_config, "MODEL_OVERRIDE", None)
    monkeypatch.setattr(default_config, "MODEL_DICT", models)
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path))
    for name in present:
        (tmp_path / name).write_bytes(b"x")
    return setup_cli._check_models_in_use()


def test_a_cluster_without_configured_models_needs_cpsam(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    check = _models_check(monkeypatch, tmp_path, {})
    assert not check.ok and not check.required
    assert "models pull cpsam" in check.fix
    assert _models_check(monkeypatch, tmp_path, {}, "cpsam").ok


def test_missing_configured_models_name_their_fix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings.write_user_config({"site": "sussex"})
    models = {"nuclei": "Nuclei_Hoechst", "RPE": "cp3:mine", "U2OS": "there"}
    check = _models_check(monkeypatch, tmp_path, models, "there")
    assert check.detail == "not downloaded: Nuclei_Hoechst, cp3:mine"
    assert "models pull hocheggerlab" in check.fix
    assert "Copy mine into" in check.fix


def test_models_pull_cpsam(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from omero_screen import stock_models

    (tmp_path / "server").write_bytes(b"sam")
    monkeypatch.setattr(
        stock_models,
        "CELLPOSE4_SHA256",
        {"cpsam": hashlib.sha256(b"sam").hexdigest()},
    )
    monkeypatch.setattr(
        stock_models, "sources", lambda name: [(tmp_path / "server").as_uri()]
    )
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
    result = runner.invoke(setup_cli.cli, ["models", "pull", "cpsam"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "cpsam").read_bytes() == b"sam"
    assert not (tmp_path / "models" / "cyto3").exists()
