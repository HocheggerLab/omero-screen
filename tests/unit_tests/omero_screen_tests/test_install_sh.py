"""``install.sh`` end to end, offline: ``curl`` and ``uv`` are stubs.

The stub ``curl`` serves a fake release tarball (or fails, like a network
outage); the stub ``uv sync`` makes a ``.venv`` with a fake ``omero-screen``.
"""

import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
INSTALL_SH = REPO_ROOT / "install.sh"

CURL = """#!/bin/sh
# Stub curl: -o FILE URL downloads, otherwise print to stdout.
out=""; url=""
while [ $# -gt 0 ]; do
    case "$1" in -o) out="$2"; shift ;; -*) ;; *) url="$1" ;; esac
    shift
done
[ -f "$FAKE/offline" ] && exit 6
case "$url" in
    *api.github.com*) cat "$FAKE/tags.json" ;;
    *.tar.gz) cp "$FAKE/$(basename "$url")" "$out" ;;
    *) exit 22 ;;
esac
"""

UV = """#!/bin/sh
# Stub uv: sync makes a venv with a fake omero-screen that logs its arguments.
case "$1" in
    tool) [ "$2" = dir ] && printf '%s\\n' "$FAKE/bin" ;;
    sync)
        echo "$* UV_COMPILE_BYTECODE_TIMEOUT=$UV_COMPILE_BYTECODE_TIMEOUT UV_HTTP_TIMEOUT=$UV_HTTP_TIMEOUT" >> "$FAKE/uv.log"
        mkdir -p .venv/bin
        printf '#!/bin/sh\\necho "$@" >> "%s/omero-screen.log"\\n' "$FAKE" > .venv/bin/omero-screen
        chmod +x .venv/bin/omero-screen
        case "$*" in *"--group gui"*)
            printf '#!/bin/sh\\n' > .venv/bin/napari; chmod +x .venv/bin/napari ;;
        esac ;;
esac
"""

# Stub keychain tools: never touch the real keychain; log the call, then
# report "no more items" so the uninstaller's delete loop ends.
KEYCHAIN = """#!/bin/sh
echo "$0 $*" >> "$FAKE/keychain.log"
exit 44
"""


def _release(fake: Path, tag: str) -> None:
    """A release tarball like GitHub's: one top folder holding the repo."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("uv.lock", "install.sh"):
            data = INSTALL_SH.read_bytes() if name == "install.sh" else b"lock"
            info = tarfile.TarInfo(f"omero-screen-{tag}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (fake / f"{tag}.tar.gz").write_bytes(buf.getvalue())


@pytest.fixture
def fake(tmp_path: Path) -> Path:
    fake = tmp_path / "fake"
    stubs = fake / "stubs"
    stubs.mkdir(parents=True)
    (fake / "bin").mkdir()
    stubbed = (
        ("curl", CURL),
        ("uv", UV),
        ("security", KEYCHAIN),
        ("secret-tool", KEYCHAIN),
    )
    for name, script in stubbed:
        (stubs / name).write_text(script)
        (stubs / name).chmod(0o755)
    tags = [f"omero-screen-v0.8.{n}" for n in (9, 10, 11)]
    (fake / "tags.json").write_text(json.dumps([{"name": t} for t in tags]))
    for tag in tags:
        _release(fake, tag)
    return fake


def _run(fake: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["sh", str(INSTALL_SH), *args],
        env={
            "PATH": f"{fake / 'stubs'}:{fake / 'bin'}:/usr/bin:/bin",
            "HOME": str(fake / "home"),
            "FAKE": str(fake),
            "OMERO_SCREEN_NO_SETUP": "1",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _home(fake: Path) -> Path:
    return fake / "home" / ".local" / "share" / "omero-screen"


def test_installs_the_latest_release_and_links_the_commands(
    fake: Path,
) -> None:
    result = _run(fake)
    assert result.returncode == 0, result.stderr
    home = _home(fake)
    assert os.readlink(home / "current") == str(home / "omero-screen-v0.8.11")
    assert os.readlink(fake / "bin" / "omero-screen").startswith(str(home))
    assert (
        "INSTALLED_BIN_DIR='" + str(fake / "bin")
        in (home / "install.env").read_text()
    )
    assert "models pull stock" in (fake / "omero-screen.log").read_text()


def test_a_failed_download_stops_cleanly(fake: Path) -> None:
    (fake / "offline").touch()
    result = _run(fake, OMERO_SCREEN_VERSION="0.8.10")
    assert result.returncode != 0
    assert "could not download" in result.stderr
    assert "pyproject" not in result.stderr
    assert not list(_home(fake).glob("omero-screen-v*"))


def test_an_update_keeps_only_the_previous_release(fake: Path) -> None:
    for version in ("0.8.9", "0.8.10", "0.8.11"):
        result = _run(fake, OMERO_SCREEN_VERSION=version)
        assert result.returncode == 0, result.stderr
    releases = sorted(p.name for p in _home(fake).glob("omero-screen-v*"))
    assert releases == ["omero-screen-v0.8.10", "omero-screen-v0.8.11"]


def test_uninstall_removes_only_our_links(fake: Path) -> None:
    assert _run(fake).returncode == 0
    own_napari = fake / "bin" / "napari"
    own_napari.unlink(missing_ok=True)  # replace our link with the user's own
    own_napari.write_text("#!/bin/sh\n")  # the user's own, not a link to us
    config = fake / "home" / ".config" / "omero-screen"
    config.mkdir(parents=True)

    result = _run(fake, "--uninstall")
    assert result.returncode == 0, result.stderr
    assert not _home(fake).exists()
    assert not (fake / "bin" / "omero-screen").exists()
    assert own_napari.exists()
    assert config.exists()  # kept without --purge


def test_uninstall_purge_removes_the_settings(fake: Path) -> None:
    assert _run(fake).returncode == 0
    config = fake / "home" / ".config" / "omero-screen"
    config.mkdir(parents=True)
    result = _run(fake, "--uninstall", "--purge")
    assert result.returncode == 0, result.stderr
    assert not config.exists()
    assert "omero-screen" in (fake / "keychain.log").read_text()


def test_uninstall_refuses_a_folder_that_is_not_an_install(fake: Path) -> None:
    other = fake / "home" / "precious"
    other.mkdir(parents=True)
    result = _run(fake, "--uninstall", OMERO_SCREEN_HOME=str(other))
    assert result.returncode != 0
    assert other.exists()


def _sync_args(fake: Path) -> str:
    return (fake / "uv.log").read_text().splitlines()[-1]


def test_a_desktop_install_has_the_gui(fake: Path) -> None:
    result = _run(fake)
    assert result.returncode == 0, result.stderr
    assert "--group gui" in _sync_args(fake)
    assert (fake / "bin" / "napari").is_symlink()
    assert (
        "INSTALLED_HEADLESS='0'" in (_home(fake) / "install.env").read_text()
    )


def test_a_slurm_cluster_installs_headless(fake: Path) -> None:
    sbatch = fake / "stubs" / "sbatch"
    sbatch.write_text("#!/bin/sh\n")
    sbatch.chmod(0o755)
    result = _run(fake)
    assert result.returncode == 0, result.stderr
    assert "Headless install" in result.stdout
    assert "--group gui" not in _sync_args(fake)
    assert not (fake / "bin" / "napari").exists()
    env = (_home(fake) / "install.env").read_text()
    assert "INSTALLED_HEADLESS='1'" in env
    assert "napari" not in env


def test_inside_a_slurm_job_installs_headless(fake: Path) -> None:
    result = _run(fake, SLURM_JOB_ID="123")
    assert result.returncode == 0, result.stderr
    assert "--group gui" not in _sync_args(fake)


def test_headless_can_be_forced_off(fake: Path) -> None:
    result = _run(fake, SLURM_JOB_ID="123", OMERO_SCREEN_HEADLESS="0")
    assert result.returncode == 0, result.stderr
    assert "--group gui" in _sync_args(fake)


def test_an_update_keeps_the_headless_choice(fake: Path) -> None:
    assert (
        _run(
            fake, OMERO_SCREEN_HEADLESS="1", OMERO_SCREEN_VERSION="0.8.10"
        ).returncode
        == 0
    )
    result = _run(fake, OMERO_SCREEN_VERSION="0.8.11")
    assert result.returncode == 0, result.stderr
    assert "--group gui" not in _sync_args(fake)


def test_a_bad_headless_value_is_refused(fake: Path) -> None:
    result = _run(fake, OMERO_SCREEN_HEADLESS="yes")
    assert result.returncode != 0
    assert "must be 0 or 1" in result.stderr


def test_downloads_get_a_longer_timeout_unless_set(fake: Path) -> None:
    assert _run(fake).returncode == 0
    assert _sync_args(fake).endswith("UV_HTTP_TIMEOUT=300")
    assert _run(fake, UV_HTTP_TIMEOUT="42").returncode == 0
    assert _sync_args(fake).endswith("UV_HTTP_TIMEOUT=42")


def test_compiling_gets_a_longer_timeout_unless_set(fake: Path) -> None:
    assert _run(fake).returncode == 0
    assert "UV_COMPILE_BYTECODE_TIMEOUT=600 " in _sync_args(fake)
    assert _run(fake, UV_COMPILE_BYTECODE_TIMEOUT="99").returncode == 0
    assert "UV_COMPILE_BYTECODE_TIMEOUT=99 " in _sync_args(fake)


def test_a_branch_refetch_keeps_the_environment(fake: Path) -> None:
    _release(fake, "testbranch")
    assert _run(fake, OMERO_SCREEN_BRANCH="testbranch").returncode == 0
    venv = _home(fake) / "branch-testbranch" / ".venv"
    (venv / "compiled-marker").write_text("")
    result = _run(fake, OMERO_SCREEN_BRANCH="testbranch")
    assert result.returncode == 0, result.stderr
    assert "Downloading branch-testbranch" in result.stdout  # source refreshed
    assert (venv / "compiled-marker").exists()  # environment kept


def test_compiling_is_announced_as_its_own_step(fake: Path) -> None:
    result = _run(fake)
    assert result.returncode == 0, result.stderr
    syncs = (fake / "uv.log").read_text().splitlines()[-2:]
    assert "--compile-bytecode" not in syncs[0]
    assert "--compile-bytecode" in syncs[1]
    # Both syncs select the same groups, so the second removes nothing.
    assert (
        syncs[0].split(" UV_")[0] + " --compile-bytecode"
        == syncs[1].split(" UV_")[0]
    )
    assert "Compiling Python files" in result.stdout


def test_training_is_installed_by_default(fake: Path) -> None:
    assert _run(fake).returncode == 0
    assert "--group training" in _sync_args(fake)
    assert (
        "INSTALLED_TRAINING='1'" in (_home(fake) / "install.env").read_text()
    )


def test_no_training_leaves_it_out_and_updates_keep_that(fake: Path) -> None:
    result = _run(fake, "--no-training", OMERO_SCREEN_VERSION="0.8.10")
    assert result.returncode == 0, result.stderr
    assert "--group training" not in _sync_args(fake)
    assert "Without classifier training" in result.stdout
    assert (
        "INSTALLED_TRAINING='0'" in (_home(fake) / "install.env").read_text()
    )
    assert _run(fake, OMERO_SCREEN_VERSION="0.8.11").returncode == 0
    assert "--group training" not in _sync_args(fake)


def test_headless_installs_get_training_too(fake: Path) -> None:
    assert _run(fake, SLURM_JOB_ID="1").returncode == 0
    args = _sync_args(fake)
    assert "--group gui" not in args and "--group training" in args


def test_a_bad_training_value_is_refused(fake: Path) -> None:
    result = _run(fake, OMERO_SCREEN_TRAINING="yes")
    assert result.returncode != 0
    assert "must be 0 or 1" in result.stderr


DOCKER = """#!/bin/sh
# Stub docker: `docker info` succeeds unless the daemon is "stopped".
if [ "$1" = info ] && [ -f "$FAKE/docker-denied" ]; then
    echo "permission denied while trying to connect to the Docker daemon socket" >&2
    exit 1
fi
[ "$1" = info ] && [ -f "$FAKE/docker-stopped" ] && exit 1
exit 0
"""


def _with_docker(fake: Path) -> None:
    (fake / "stubs" / "docker").write_text(DOCKER)
    (fake / "stubs" / "docker").chmod(0o755)


def test_local_server_starts_the_server_after_installing(fake: Path) -> None:
    _with_docker(fake)
    result = _run(fake, "--local-server")
    assert result.returncode == 0, result.stderr
    log = (fake / "omero-screen.log").read_text()
    assert "server start" in log
    assert "setup" not in log.replace("server start", "")


@pytest.mark.skipif(
    shutil.which("docker", path="/usr/bin:/bin") is not None,
    reason="docker is installed in the system path the test runs with",
)
def test_local_server_without_docker_stops_before_downloading(
    fake: Path,
) -> None:
    result = _run(fake, "--local-server")
    assert result.returncode != 0
    assert "needs Docker" in result.stderr
    assert not _home(fake).exists()


def test_local_server_with_docker_stopped_says_start_it(fake: Path) -> None:
    _with_docker(fake)
    (fake / "docker-stopped").touch()
    result = _run(fake, OMERO_SCREEN_LOCAL_SERVER="1")
    assert result.returncode != 0
    assert "Docker running" in result.stderr
    assert not _home(fake).exists()


def test_local_server_without_docker_permission_says_join_the_group(
    fake: Path,
) -> None:
    _with_docker(fake)
    (fake / "docker-denied").touch()
    result = _run(fake, "--local-server")
    assert result.returncode != 0
    assert "usermod -aG docker" in result.stderr
    assert not _home(fake).exists()


def _with_betas(fake: Path, *tags: str) -> None:
    """Add tags to the fake GitHub (and a release tarball for each)."""
    names = [t["name"] for t in json.loads((fake / "tags.json").read_text())]
    names += tags
    (fake / "tags.json").write_text(json.dumps([{"name": t} for t in names]))
    for tag in tags:
        _release(fake, tag)


def test_the_stable_channel_never_installs_a_beta(fake: Path) -> None:
    _with_betas(fake, "omero-screen-v0.9.0b1", "omero-screen-v0.9.0b2")
    result = _run(fake)
    assert result.returncode == 0, result.stderr
    home = _home(fake)
    assert os.readlink(home / "current") == str(home / "omero-screen-v0.8.11")
    assert "INSTALLED_CHANNEL='stable'" in (home / "install.env").read_text()


def test_beta_installs_the_newest_pre_release(fake: Path) -> None:
    _with_betas(
        fake,
        "omero-screen-v0.9.0b2",
        "omero-screen-v0.9.0b10",
        "cellview-v9.9.9",
    )
    result = _run(fake, "--beta")
    assert result.returncode == 0, result.stderr
    home = _home(fake)
    assert os.readlink(home / "current") == str(
        home / "omero-screen-v0.9.0b10"
    )
    assert "INSTALLED_CHANNEL='beta'" in (home / "install.env").read_text()


def test_beta_takes_the_release_over_its_own_pre_releases(fake: Path) -> None:
    _with_betas(fake, "omero-screen-v0.9.0b3", "omero-screen-v0.9.0")
    result = _run(fake, OMERO_SCREEN_CHANNEL="beta")
    assert result.returncode == 0, result.stderr
    home = _home(fake)
    assert os.readlink(home / "current") == str(home / "omero-screen-v0.9.0")


def test_an_update_keeps_the_channel_and_stable_switches_back(
    fake: Path,
) -> None:
    _with_betas(fake, "omero-screen-v0.9.0b1")
    assert _run(fake, "--beta").returncode == 0
    home = _home(fake)
    assert _run(fake).returncode == 0
    assert os.readlink(home / "current") == str(home / "omero-screen-v0.9.0b1")
    result = _run(fake, "--stable")
    assert result.returncode == 0, result.stderr
    assert os.readlink(home / "current") == str(home / "omero-screen-v0.8.11")
    assert "INSTALLED_CHANNEL='stable'" in (home / "install.env").read_text()


def test_a_bad_channel_is_refused(fake: Path) -> None:
    result = _run(fake, OMERO_SCREEN_CHANNEL="nightly")
    assert result.returncode != 0
    assert "stable or beta" in result.stderr


def test_notebooks_are_left_out_by_default(fake: Path) -> None:
    assert _run(fake).returncode == 0
    assert "--group notebooks" not in _sync_args(fake)
    assert "INSTALLED_NOTEBOOKS='0'" in (_home(fake) / "install.env").read_text()


def test_notebooks_option_adds_jupyterlab_and_updates_keep_it(fake: Path) -> None:
    result = _run(fake, "--notebooks", OMERO_SCREEN_VERSION="0.8.10")
    assert result.returncode == 0, result.stderr
    assert "--group notebooks" in _sync_args(fake)
    assert "INSTALLED_NOTEBOOKS='1'" in (_home(fake) / "install.env").read_text()
    assert _run(fake, OMERO_SCREEN_VERSION="0.8.11").returncode == 0
    assert "--group notebooks" in _sync_args(fake)
    assert _run(fake, OMERO_SCREEN_NOTEBOOKS="0").returncode == 0
    assert "--group notebooks" not in _sync_args(fake)


def test_a_bad_notebooks_value_is_refused(fake: Path) -> None:
    result = _run(fake, OMERO_SCREEN_NOTEBOOKS="yes")
    assert result.returncode != 0
    assert "must be 0 or 1" in result.stderr
