"""Tests for omero_screen.config.set_env_vars and project-root discovery."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from omero_screen.config import find_project_root, set_env_vars, switch_env


@pytest.fixture(autouse=True)
def _restore_environ():
    """``set_env_vars`` writes to ``os.environ``; undo that after each test."""
    saved = dict(os.environ)
    os.environ.pop("OMERO_SCREEN_PROJECT_ROOT", None)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize(
    "env, expected_host, expected_loglevel",
    [
        ("development", "localhost", "DEBUG"),
        ("production", "ome2.hpc.sussex.ac.uk", "WARNING"),
    ],
)
def test_env_specific_config_loads(
    env,
    expected_host,
    expected_loglevel,
    test_env_files,
    monkeypatch,
    clean_env,
):
    """Test that environment-specific config files are loaded correctly."""
    os.environ["ENV"] = env

    def mock_find_project_root():
        return test_env_files

    monkeypatch.setattr("omero_screen.config.find_project_root", mock_find_project_root)

    set_env_vars()
    host = os.getenv("HOST")
    loglevel = os.getenv("LOG_LEVEL")

    assert host == expected_host, "Host is not correct"
    assert loglevel == expected_loglevel, "Log level is not correct"


def test_default_to_development(test_env_files, monkeypatch, clean_env):
    """Test that when ENV is not set, it defaults to development environment."""

    def mock_find_project_root():
        return test_env_files

    monkeypatch.setattr("omero_screen.config.find_project_root", mock_find_project_root)

    set_env_vars()
    host = os.getenv("HOST")
    loglevel = os.getenv("LOG_LEVEL")

    assert host == "localhost", "Host should default to development value"
    assert loglevel == "DEBUG", "Log level should default to development value"


def test_fallback_to_default_env(tmp_path, monkeypatch, clean_env):
    """Test fallback to .env when environment-specific file doesn't exist."""
    # Create a temporary .env file
    env_file = tmp_path / ".env"
    env_file.write_text("HOST=fallback-host\nLOG_LEVEL=INFO")

    def mock_find_project_root():
        return tmp_path

    monkeypatch.setattr("omero_screen.config.find_project_root", mock_find_project_root)

    # Set an environment that doesn't have a specific config
    os.environ["ENV"] = "staging"

    set_env_vars()
    assert os.getenv("HOST") == "fallback-host", (
        "Should use fallback .env values"
    )
    assert os.getenv("LOG_LEVEL") == "INFO", "Should use fallback .env values"


def test_no_config_files_is_not_an_error(tmp_path, monkeypatch, clean_env):
    """Without any configuration, importing succeeds and nothing is set.

    CellView and the plots work offline; a missing OMERO login is reported
    when a connection is made (``omero_screen.settings.login``).
    """
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    monkeypatch.setattr("omero_screen.config.project_root", tmp_path)

    set_env_vars()

    assert os.getenv("HOST") is None


def test_package_root_fallback_when_cwd_has_no_config(
    tmp_path, monkeypatch, clean_env
):
    """Config falls back to the package root when the cwd repo has no .env."""
    # cwd-discovered root: a different repo with no omero-screen config.
    other_repo = tmp_path / "other_repo"
    other_repo.mkdir()
    # package-relative root: where our .env.{env} actually lives.
    package_root = tmp_path / "omero_screen_repo"
    package_root.mkdir()
    (package_root / ".env.production").write_text(
        "HOST=prod-host\nDATABASE_PATH=/data/prod.duckdb"
    )

    monkeypatch.setattr(
        "omero_screen.config.find_project_root", lambda: other_repo
    )
    monkeypatch.setattr("omero_screen.config.project_root", package_root)
    os.environ["ENV"] = "production"

    set_env_vars()

    assert os.getenv("HOST") == "prod-host"
    assert os.getenv("DATABASE_PATH") == "/data/prod.duckdb"


def test_find_project_root_with_override(monkeypatch, tmp_path):
    """Test that OMERO_SCREEN_PROJECT_ROOT override works."""
    test_root = tmp_path / "custom_project"
    test_root.mkdir()

    monkeypatch.setenv("OMERO_SCREEN_PROJECT_ROOT", str(test_root))

    result = find_project_root()
    assert result == test_root.resolve()


def test_find_project_root_git_detection(monkeypatch, tmp_path):
    """Test that git repository detection works."""
    # Create a mock git repo
    git_root = tmp_path / "repo"
    git_root.mkdir()
    (git_root / ".git").mkdir()

    # Create subdir and change to it
    subdir = git_root / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)

    # Clear any override
    monkeypatch.delenv("OMERO_SCREEN_PROJECT_ROOT", raising=False)

    result = find_project_root()
    assert result == git_root


def test_find_project_root_project_markers(monkeypatch, tmp_path):
    """Test that project markers detection works."""
    # Create a project with markers
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text("test")

    # Create subdir and change to it
    subdir = project_root / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)

    # Clear any override
    monkeypatch.delenv("OMERO_SCREEN_PROJECT_ROOT", raising=False)

    result = find_project_root()
    assert result == project_root


def test_switch_env_drops_variables_only_the_first_file_set(
    tmp_path, monkeypatch, clean_env
):
    """A variable only the default file sets must not leak into the new env."""
    (tmp_path / ".env.development").write_text(
        "HOST=dev-host\nDATABASE_PATH=/dev/db\n"
    )
    (tmp_path / ".env.e2etest").write_text("HOST=test-host\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    monkeypatch.delenv("DATABASE_PATH", raising=False)

    set_env_vars()  # what the package import does
    assert os.environ["DATABASE_PATH"] == "/dev/db"

    switch_env("e2etest")
    assert os.environ["HOST"] == "test-host"
    assert "DATABASE_PATH" not in os.environ
    assert os.environ["ENV"] == "e2etest"


def test_switch_env_unsets_variables_that_were_absent(
    tmp_path, monkeypatch, clean_env
):
    (tmp_path / ".env.development").write_text("ONLY_DEV=1\nHOST=a\n")
    (tmp_path / ".env.production").write_text("HOST=b\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    monkeypatch.delenv("ONLY_DEV", raising=False)

    set_env_vars()
    switch_env("production")
    assert "ONLY_DEV" not in os.environ
    assert os.environ["HOST"] == "b"


def test_environment_variables_beat_the_env_file(
    tmp_path, monkeypatch, clean_env
):
    """Documented precedence: environment > .env, also after ``--env``."""
    (tmp_path / ".env.development").write_text("HOST=dev\nDATABASE_PATH=/dev\n")
    (tmp_path / ".env.production").write_text("HOST=prod\nDATABASE_PATH=/prod\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    os.environ["DATABASE_PATH"] = "/mine"

    set_env_vars()
    assert (os.environ["HOST"], os.environ["DATABASE_PATH"]) == ("dev", "/mine")
    switch_env("production")
    assert (os.environ["HOST"], os.environ["DATABASE_PATH"]) == ("prod", "/mine")


def test_env_file_beats_the_user_config(tmp_path, monkeypatch, clean_env):
    """``--env`` after an import that applied the user config."""
    from omero_screen import settings

    settings.write_user_config({"omero": {"host": "configured"}})
    (tmp_path / ".env.production").write_text("HOST=prod\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    monkeypatch.setattr("omero_screen.config.project_root", tmp_path)

    set_env_vars()
    assert os.environ["HOST"] == "configured"
    switch_env("production")
    assert os.environ["HOST"] == "prod"


def test_child_process_can_switch_env(tmp_path, monkeypatch, clean_env):
    """A child inherits loaded values but doesn't mistake them for the user's.

    ``cellview explore`` starts a notebook that sets ``ENV=production`` before
    importing: it must not keep the parent's development database. A value
    changed on the way is the user's own.
    """
    (tmp_path / ".env.development").write_text("DATABASE_PATH=/dev\nA=dev\n")
    (tmp_path / ".env.production").write_text("DATABASE_PATH=/prod\nA=prod\n")
    os.environ["OMERO_SCREEN_PROJECT_ROOT"] = str(tmp_path)
    os.environ.pop("DATABASE_PATH", None)
    set_env_vars()
    assert os.environ["DATABASE_PATH"] == "/dev"

    code = (
        "import os; os.environ['ENV'] = 'production'; import omero_screen;"
        "print(os.environ['DATABASE_PATH'], os.environ['A'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "A": "mine"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["/prod", "mine"]


def test_desktop_username_does_not_beat_the_env_file(
    tmp_path, monkeypatch, clean_env
):
    """Linux desktops export USERNAME=<login>; tcsh exports HOST=<machine>."""
    (tmp_path / ".env.development").write_text("HOST=dev\nUSERNAME=root\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    os.environ.update(LOGNAME="ab123", USERNAME="ab123", HOST=socket.gethostname())
    set_env_vars()
    assert (os.environ["HOST"], os.environ["USERNAME"]) == ("dev", "root")


def test_username_given_with_a_host_is_the_users(
    tmp_path, monkeypatch, clean_env
):
    (tmp_path / ".env.development").write_text("HOST=dev\nUSERNAME=root\n")
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    os.environ.update(LOGNAME="ab123", USERNAME="ab123", HOST="omero.example")
    set_env_vars()
    assert (os.environ["HOST"], os.environ["USERNAME"]) == (
        "omero.example",
        "ab123",
    )


def test_desktop_username_stays_when_nothing_else_sets_it(
    tmp_path, monkeypatch, clean_env
):
    monkeypatch.setattr("omero_screen.config.find_project_root", lambda: tmp_path)
    monkeypatch.setattr("omero_screen.config.project_root", tmp_path)
    os.environ.update(LOGNAME="ab123", USERNAME="ab123")
    set_env_vars()
    assert os.environ["USERNAME"] == "ab123"


@pytest.fixture
def release_in_checkout(tmp_path, monkeypatch, clean_env) -> tuple[Path, Path]:
    """``(release, checkout)``: an installed release, run inside a checkout."""
    release = tmp_path / "share" / "omero-screen-v1.2.3"
    release.mkdir(parents=True)
    (release.parent / "install.env").write_text("INSTALLED_CHANNEL='stable'\n")
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    for env in ("development", "production"):
        (checkout / f".env.{env}").write_text(f"HOST=checkout-{env}\n")
    (checkout / ".env").write_text("HOST=checkout-plain\n")
    monkeypatch.setattr("omero_screen.config.project_root", release)
    monkeypatch.chdir(checkout)
    os.environ.pop("ENV", None)
    return release, checkout


def test_release_ignores_the_checkouts_env_files(release_in_checkout):
    from omero_screen import config

    assert config.install_kind() == "release"
    set_env_vars()
    assert "HOST" not in os.environ
    assert config.loaded_env_file is None


def test_release_reads_a_requested_env(release_in_checkout):
    switch_env("production")
    assert os.environ["HOST"] == "checkout-production"
    # Only the named file, not a stray .env.
    switch_env("staging")
    assert "HOST" not in os.environ


def test_release_reads_env_from_its_own_folder(release_in_checkout):
    """Where omero-screen-sbatch requires the file of ``--env``."""
    release, _ = release_in_checkout
    (release / ".env.cluster").write_text("HOST=cluster\n")
    switch_env("cluster")
    assert os.environ["HOST"] == "cluster"


def test_release_reads_env_files_of_an_explicit_root(release_in_checkout):
    _, checkout = release_in_checkout
    os.environ["OMERO_SCREEN_PROJECT_ROOT"] = str(checkout)
    set_env_vars()
    assert os.environ["HOST"] == "checkout-development"


def test_git_checkout_is_not_a_release(release_in_checkout, monkeypatch):
    from omero_screen import config

    release, checkout = release_in_checkout
    (release / ".git").write_text("gitdir: elsewhere\n")  # a git worktree
    assert config.install_kind() == "development checkout"
    # Neither is an unpacked source tree without the installer's manifest.
    monkeypatch.setattr("omero_screen.config.project_root", checkout / "app")
    assert config.install_kind() == "package"
