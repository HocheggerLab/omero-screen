"""Tests for ``scripts/manage_test_server.sh`` with Docker and uv stubbed.

``PATH`` holds only the stubs and a few core tools, so the script can reach
neither a real Docker nor a real OMERO server.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "manage_test_server.sh"
BASH = shutil.which("bash") or "/bin/bash"

# State lives in files under $FAKE: `up` = our container runs, `v1`/`noplugin` =
# which compose exists, `other` = where another container publishes 4064.
DOCKER = """#!/bin/sh
echo "docker $* [bind=$OMERO_SCREEN_SERVER_BIND]" >> "$FAKE/log"
if [ "$1" = compose ]; then
    [ -f "$FAKE/noplugin" ] && exit 1
    shift
    exec "$FAKE/compose" "$@"
fi
case "$1" in
    info) [ ! -f "$FAKE/daemon-down" ] ;;
    ps) [ ! -f "$FAKE/other" ] || echo omero-screen-omeroserver-1 ;;
    port) echo "4064/tcp -> $(cat "$FAKE/other"):4064" ;;
esac
"""
COMPOSE = """#!/bin/sh
case "$*" in
    "version --short") if [ -f "$FAKE/v1" ]; then echo 1.29.2; else echo 2.39.0; fi ;;
    *" up -d") [ ! -f "$FAKE/up-fails" ] || exit 1; touch "$FAKE/up" ;;
    *" down") rm -f "$FAKE/up" ;;
    *" port omeroserver 4064") [ -f "$FAKE/up" ] && echo 127.0.0.2:4064 ;;
esac
"""
DOCKER_COMPOSE = """#!/bin/sh
echo "docker-compose $*" >> "$FAKE/log"
exec "$FAKE/compose" "$@"
"""
# Exits with the code in $FAKE/login: 0 logged in, 3 not ready, else broken.
UV = """#!/bin/sh
echo "uv login" >> "$FAKE/log"
[ ! -f "$FAKE/dies" ] || rm -f "$FAKE/up"
code=$(cat "$FAKE/login")
[ "$code" = 1 ] && echo "ModuleNotFoundError: omero" >&2
exit "$code"
"""


class Server:
    """The script with stubbed tools; ``fake`` holds their state and log."""

    def __init__(self, fake: Path) -> None:
        self.fake = fake
        self.bin = fake / "bin"
        self.bin.mkdir()
        for tool in ("dirname", "grep", "cat", "touch", "rm", "sh"):
            path = shutil.which(tool)
            assert path is not None
            (self.bin / tool).symlink_to(path)
        self.stub("docker", DOCKER)
        self.stub("uv", UV)
        self.stub("uname", "#!/bin/sh\necho Linux\n")
        self.stub("sleep", "#!/bin/sh\nexit 0\n")
        (fake / "compose").write_text(COMPOSE)
        (fake / "compose").chmod(0o755)
        (fake / "login").write_text("0")

    def stub(self, name: str, text: str) -> None:
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [BASH, str(SCRIPT), *args],
            env={
                "PATH": str(self.bin),
                "FAKE": str(self.fake),
                "OMERO_TEST_SERVER_TIMEOUT": "0",
            },
            cwd=self.fake,  # works from any folder
            capture_output=True,
            text=True,
            timeout=30,
        )

    @property
    def log(self) -> str:
        path = self.fake / "log"
        return path.read_text() if path.exists() else ""


@pytest.fixture
def server(tmp_path: Path) -> Server:
    return Server(tmp_path)


def test_start_runs_its_own_project_on_its_own_address(server: Server) -> None:
    result = server.run("start")
    assert result.returncode == 0, result.stderr
    assert "ready: 127.0.0.2:4064" in result.stdout
    up = next(line for line in server.log.splitlines() if " up -d" in line)
    assert "-p omero-screen-test up -d [bind=127.0.0.2]" in up
    compose_file = up.split(" -f ")[1].split(" -p ")[0]
    assert Path(compose_file).is_absolute() and Path(compose_file).is_file()


def test_every_compose_call_names_the_test_project(server: Server) -> None:
    for command in ("start", "status", "restart", "stop"):
        assert server.run(command).returncode == 0
    calls = [
        line
        for line in server.log.splitlines()
        if line.startswith("docker compose") and "version" not in line
    ]
    assert calls
    assert all(" -p omero-screen-test " in line for line in calls)
    assert "--volumes" not in server.log


def test_start_when_running_only_checks_the_login(server: Server) -> None:
    (server.fake / "up").touch()
    result = server.run("start")
    assert result.returncode == 0
    assert "already running" in result.stdout
    assert " up -d" not in server.log
    assert "uv login" in server.log


def test_start_fails_when_omero_never_accepts_a_login(server: Server) -> None:
    (server.fake / "login").write_text("3")
    result = server.run("start")
    assert result.returncode == 1
    assert "did not accept a login within 0 s" in result.stderr


def test_a_login_does_not_count_if_our_container_is_down(server: Server) -> None:
    """A dev server on 0.0.0.0 also answers on 127.0.0.2."""
    (server.fake / "dies").touch()
    result = server.run("start")
    assert result.returncode == 1
    assert "container is not running" in result.stderr
    assert "ready" not in result.stdout


def test_start_reports_a_broken_python_environment(server: Server) -> None:
    (server.fake / "login").write_text("1")
    result = server.run("start")
    assert result.returncode == 1
    assert "ModuleNotFoundError" in result.stderr


def test_start_fails_when_compose_up_fails(server: Server) -> None:
    (server.fake / "up-fails").touch()
    result = server.run("start")
    assert result.returncode == 1
    assert "uv login" not in server.log


def test_start_names_a_server_published_on_all_interfaces(server: Server) -> None:
    (server.fake / "other").write_text("0.0.0.0")
    result = server.run("start")
    assert result.returncode == 1
    assert "omero-screen-omeroserver-1 already uses port" in result.stderr
    assert "OMERO_DEV_BIND=127.0.0.1" in result.stderr
    assert " up -d" not in server.log
    assert " down" not in server.log and " stop" not in server.log


def test_start_runs_beside_a_server_on_another_address(server: Server) -> None:
    (server.fake / "other").write_text("127.0.0.1")
    assert server.run("start").returncode == 0


def test_macos_without_the_loopback_alias_says_how_to_add_it(
    server: Server,
) -> None:
    server.stub("uname", "#!/bin/sh\necho Darwin\n")
    server.stub("ifconfig", "#!/bin/sh\necho '\tinet 127.0.0.1 netmask 0xff000000'\n")
    result = server.run("start")
    assert result.returncode == 1
    assert "sudo ifconfig lo0 alias 127.0.0.2" in result.stderr
    server.stub("ifconfig", "#!/bin/sh\necho '\tinet 127.0.0.2 netmask 0xff000000'\n")
    assert server.run("start").returncode == 0


def test_falls_back_to_docker_compose(server: Server) -> None:
    (server.fake / "noplugin").touch()
    server.stub("docker-compose", DOCKER_COMPOSE)
    assert server.run("start").returncode == 0
    assert "docker-compose -f" in server.log
    (server.fake / "v1").touch()
    result = server.run("start")
    assert result.returncode == 1
    assert "v1" in result.stderr


def test_no_compose_at_all_says_so(server: Server) -> None:
    (server.fake / "noplugin").touch()
    result = server.run("status")
    assert result.returncode == 1
    assert "Docker Compose not found" in result.stderr


def test_status(server: Server) -> None:
    assert "not running" in server.run("status").stdout
    (server.fake / "up").touch()
    assert "running on 127.0.0.2:4064" in server.run("status").stdout
    (server.fake / "daemon-down").touch()
    assert server.run("status").returncode == 1


def test_unknown_command_prints_the_usage(server: Server) -> None:
    result = server.run("remove")
    assert result.returncode == 1
    assert "start|stop|status|restart" in result.stderr
