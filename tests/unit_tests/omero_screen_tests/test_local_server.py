"""``omero-screen server``: the local OMERO server in Docker, with Docker stubbed."""

import subprocess
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner

from omero_screen import local_server, settings, setup_cli


class FakeDocker:
    """Stands in for ``docker``: records commands, answers from state."""

    def __init__(self, daemon: bool = True, running: bool = False) -> None:
        self.daemon = daemon
        self.running = running
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        out, code = "", 0
        if cmd[:2] == ["docker", "info"]:
            code = 0 if self.daemon else 1
        elif "ps" in cmd:
            out = "database\nomeroserver\nomeroweb\n" if self.running else ""
        elif "up" in cmd:
            self.running = True
        elif "down" in cmd:
            self.running = False
        return subprocess.CompletedProcess(cmd, code, out, "")

    def compose_args(self) -> list[list[str]]:
        """The compose sub-commands run, e.g. ``["up", "-d"]``."""
        return [
            c[c.index(local_server.PROJECT) + 1 :]
            for c in self.calls
            if "-p" in c
        ]


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(local_server, "_run", fake)
    monkeypatch.setattr(
        local_server.shutil, "which", lambda name: f"/usr/bin/{name}"
    )
    monkeypatch.setattr(
        local_server, "port_open", lambda *a, **k: fake.running
    )
    monkeypatch.setattr(local_server, "can_login", lambda: fake.running)
    return fake


def test_compose_file_is_packaged_with_a_fixed_project_name() -> None:
    text = local_server.compose_file().read_text()
    assert f"\nname: {local_server.PROJECT}\n" in text
    for service in ("database:", "omeroserver:", "omeroweb:"):
        assert service in text
    for port in (4063, 4064, 4080):  # root/omero: this machine only
        assert (
            f'"${{OMERO_SCREEN_SERVER_BIND:-127.0.0.1}}:{port}:{port}"' in text
        )


def test_project_is_not_the_one_of_a_checkout() -> None:
    """`server remove` deletes volumes: it must not share the dev stack's."""
    assert local_server.PROJECT == "omero-screen-local"
    assert local_server.SERVER_CONTAINER == "omero-screen-local-omeroserver-1"


def test_start_brings_the_stack_up_once(docker: FakeDocker) -> None:
    assert local_server.start() is True
    assert ["up", "-d"] in docker.compose_args()
    assert local_server.start() is False
    assert docker.compose_args().count(["up", "-d"]) == 1


def test_start_refuses_a_port_used_by_something_else(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_server, "port_open", lambda *a, **k: True)
    with pytest.raises(local_server.DockerError, match="in use"):
        local_server.start()
    assert ["up", "-d"] not in docker.compose_args()


def test_docker_not_running_says_so(docker: FakeDocker) -> None:
    docker.daemon = False
    with pytest.raises(local_server.DockerError, match="not running"):
        local_server.start()


def test_docker_not_installed_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_server.shutil, "which", lambda name: None)
    with pytest.raises(local_server.DockerError, match="not installed"):
        local_server.check_docker()


def test_remove_deletes_the_volumes(docker: FakeDocker) -> None:
    local_server.remove()
    assert ["down", "--volumes"] in docker.compose_args()


def test_wait_until_ready_times_out() -> None:
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(local_server.DockerError, match="docker logs"):
        local_server.wait_until_ready(
            timeout=10,
            poll=5,
            ready=lambda: False,
            clock=lambda: now[0],
            sleep=sleep,
        )


def test_cli_start_configures_a_fresh_install(docker: FakeDocker) -> None:
    """With no config, `local` is the only profile and the default."""
    result = CliRunner().invoke(setup_cli.cli, ["server", "start"])
    assert result.exit_code == 0, result.output
    cfg = settings.load()
    assert (cfg.profile, cfg.site) == ("local", "local")
    assert cfg.get("omero", "host") == "localhost"
    assert cfg.get("omero", "username") == "root"
    pw = Path(cfg.get("omero", "password_file"))
    assert pw.read_text() == "omero"
    assert pw.stat().st_mode & 0o777 == 0o600
    assert cfg.get("paths", "cellview_db") == "~/.cellview/local.duckdb"
    assert "omero-screen test-data" in result.output


def test_cli_start_adds_local_beside_an_existing_config(
    docker: FakeDocker,
) -> None:
    """A real server's config stays the default and keeps its data paths."""
    settings.write_user_config(
        {"site": "sussex", "omero": {"username": "ab123"}}
    )
    result = CliRunner().invoke(setup_cli.cli, ["server", "start"])
    assert result.exit_code == 0, result.output
    cfg = settings.load()
    assert (cfg.profile, cfg.get("omero", "username")) == ("sussex", "ab123")
    assert cfg.get("paths", "cellview_db") == settings.DEFAULT_CELLVIEW_DB
    assert cfg.get("paths", "cache") == settings.DEFAULT_CACHE
    assert settings.load(profile="local").get("omero", "host") == "localhost"
    assert "omero-screen use local" in result.output


def test_cli_start_use_makes_local_the_default(docker: FakeDocker) -> None:
    settings.write_user_config(
        {"site": "sussex", "omero": {"username": "ab123"}}
    )
    result = CliRunner().invoke(setup_cli.cli, ["server", "start", "--use"])
    assert result.exit_code == 0, result.output
    assert settings.load().profile == "local"
    assert settings.load(profile="sussex").get("omero", "username") == "ab123"


def test_cli_reports_docker_errors_without_a_traceback(
    docker: FakeDocker,
) -> None:
    docker.daemon = False
    result = CliRunner().invoke(setup_cli.cli, ["server", "start"])
    assert result.exit_code == 1
    assert "not running" in result.output
    assert "Traceback" not in result.output


def test_cli_remove_asks_first(docker: FakeDocker) -> None:
    result = CliRunner().invoke(
        setup_cli.cli, ["server", "remove"], input="n\n"
    )
    assert result.exit_code == 1
    assert ["down", "--volumes"] not in docker.compose_args()


def test_local_profile_matches_sussex_models_and_stitching() -> None:
    """The demo must reproduce the lab's analysis: same models and calibrations."""
    local = settings.load_site("local")
    sussex = settings.load_site("sussex")
    assert local["stitching"] == sussex["stitching"]
    assert (
        local["segmentation"]["model_sets"]
        == sussex["segmentation"]["model_sets"]
    )
    assert (
        local["segmentation"]["model_set"]
        in local["segmentation"]["model_sets"]
    )
    assert (
        tomllib.loads(
            (
                Path(local_server.__file__).parents[1] / "sites" / "local.toml"
            ).read_text()
        )["omero"]["port"]
        == local_server.PORT
    )


def test_start_adds_a_missing_service(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server started before OMERO.web was in the stack gets it added."""
    monkeypatch.setattr(
        local_server, "running_services", lambda: {"database", "omeroserver"}
    )
    monkeypatch.setattr(local_server, "port_open", lambda *a, **k: True)
    assert local_server.start() is True
    assert ["up", "-d"] in docker.compose_args()


def test_docker_permission_denied_says_how_to_fix_it(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def info_denied(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(
                cmd, 1, "", "permission denied while trying to connect"
            )
        return docker(cmd)

    monkeypatch.setattr(local_server, "_run", info_denied)
    with pytest.raises(local_server.DockerError, match="usermod -aG docker"):
        local_server.check_docker()


def test_docker_not_running_on_wsl_points_at_docker_desktop(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker.daemon = False
    monkeypatch.setattr(local_server, "on_wsl", lambda: True)
    with pytest.raises(local_server.DockerError, match="WSL integration"):
        local_server.check_docker()


def test_on_wsl_reads_the_kernel_version(tmp_path: Path) -> None:
    version = tmp_path / "version"
    version.write_text("Linux version 5.15.153.1-microsoft-standard-WSL2")
    assert local_server.on_wsl(version)
    version.write_text("Linux version 6.8.0-49-generic")
    assert not local_server.on_wsl(version)
    assert not local_server.on_wsl(tmp_path / "missing")


def test_wait_until_ready_looks_can_login_up_when_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stubbing ``can_login`` must keep tests off a real server on 4064."""
    logins: list[bool] = []
    monkeypatch.setattr(local_server, "port_open", lambda *a, **k: True)
    monkeypatch.setattr(
        local_server, "can_login", lambda: not logins.append(True)
    )
    local_server.wait_until_ready(timeout=1)
    assert logins == [True]
