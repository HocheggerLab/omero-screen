"""A local OMERO server in Docker, for trying omero-screen on example data.

The server is the Compose stack in ``compose.yml`` beside this module:
PostgreSQL, OMERO.server on port 4064 and OMERO.web on port 4080, with the
login ``root`` / ``omero``. Its project name must stay different from
``omero-screen``, the name a checkout's own ``docker-compose.yml`` gets from
its folder: sharing it would let :func:`remove` delete a developer's data.

Everything here shells out to ``docker compose`` (or the older
``docker-compose``); nothing needs Docker's Python SDK.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path

#: Compose project name, also set inside ``compose.yml``.
PROJECT = "omero-screen-local"
#: The OMERO.server container (for ``docker cp`` / ``docker exec``).
SERVER_CONTAINER = f"{PROJECT}-omeroserver-1"
HOST = "localhost"
PORT = 4064
WEB_URL = "http://localhost:4080"
USERNAME = "root"
PASSWORD = "omero"
#: The stack's services.
SERVICES = frozenset({"database", "omeroserver", "omeroweb"})
#: Site profile that points omero-screen at this server.
SITE = "local"


class DockerError(RuntimeError):
    """Docker is missing, not running, or a compose command failed."""


def compose_file() -> Path:
    """The packaged ``compose.yml``."""
    return Path(str(resources.files(__name__).joinpath("compose.yml")))


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


#: Where to enable Docker for a WSL distribution.
WSL_HINT = (
    " On Windows, Docker Desktop must be running with this WSL distribution "
    "enabled: Settings > Resources > WSL integration."
)
#: What to do when the user may not talk to the Docker daemon (Linux).
PERMISSION_HINT = (
    "Docker is running, but your user may not use it. Add yourself to the "
    "docker group (sudo usermod -aG docker $USER), log out and in again, "
    "and try again."
)


def on_wsl(version_file: Path = Path("/proc/version")) -> bool:
    """Whether this is Linux under Windows (WSL)."""
    try:
        return "microsoft" in version_file.read_text().lower()
    except OSError:
        return False


def compose_command() -> list[str]:
    """``docker compose`` if available, else ``docker-compose``.

    Raises:
        DockerError: If neither is installed.
    """
    if (
        shutil.which("docker")
        and _run(["docker", "compose", "version"]).returncode == 0
    ):
        return ["docker", "compose"]
    if shutil.which("docker-compose"):
        return ["docker-compose"]
    raise DockerError(
        "Docker is not installed. Install Docker Desktop (macOS, Windows "
        "with WSL2) or Docker Engine with the compose plugin (Linux), start "
        "it, and try again." + (WSL_HINT if on_wsl() else "")
    )


def check_docker() -> None:
    """Raise unless Docker is installed and its daemon answers.

    Raises:
        DockerError: With what to do about it.
    """
    compose_command()
    result = _run(["docker", "info"])
    if result.returncode == 0:
        return
    if "permission denied" in (result.stderr + result.stdout).lower():
        raise DockerError(PERMISSION_HINT)
    raise DockerError(
        "Docker is installed but not running. Start Docker Desktop (or the "
        "Docker service: sudo systemctl start docker) and try again."
        + (WSL_HINT if on_wsl() else "")
    )


def compose(*args: str) -> subprocess.CompletedProcess[str]:
    """Run a compose command on the packaged stack.

    Raises:
        DockerError: If the command fails; the message holds its output.
    """
    cmd = [*compose_command(), "-f", str(compose_file()), "-p", PROJECT, *args]
    result = _run(cmd)
    if result.returncode != 0:
        raise DockerError(
            f"`{' '.join(cmd)}` failed:\n{(result.stderr or result.stdout).strip()}"
        )
    return result


def running_services() -> set[str]:
    """Names of the stack's services that are running."""
    result = compose("ps", "--services", "--status", "running")
    return {
        line.strip() for line in result.stdout.splitlines() if line.strip()
    }


def is_running() -> bool:
    """Whether the OMERO.server container is running."""
    return "omeroserver" in running_services()


def port_open(
    host: str = HOST, port: int = PORT, timeout: float = 1.0
) -> bool:
    """Whether something accepts TCP connections on ``host:port``."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def can_login(host: str = HOST) -> bool:
    """Whether ``root`` can log in (the server is up, not just its port)."""
    from omero.gateway import BlitzGateway

    conn = BlitzGateway(USERNAME, PASSWORD, host=host, port=PORT)
    try:
        return bool(conn.connect())
    except Exception:  # noqa: BLE001 - any failure means "not ready yet"
        return False
    finally:
        conn.close()


def wait_until_ready(
    timeout: float = 600,
    poll: float = 5,
    ready: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until OMERO accepts a login.

    A first start initialises the database and takes a minute or two.
    ``ready`` defaults to :func:`can_login`.

    Raises:
        DockerError: If it is not ready within ``timeout`` seconds.
    """
    if ready is None:
        ready = can_login
    end = clock() + timeout
    while clock() < end:
        if port_open() and ready():
            return
        sleep(poll)
    raise DockerError(
        f"OMERO did not accept a login within {timeout:.0f} s. See its log "
        f"with: docker logs {SERVER_CONTAINER}"
    )


def start() -> bool:
    """Start the stack (pulling images the first time).

    Returns:
        False if it was already running, True if it was started (or a
        missing service, e.g. OMERO.web, was added).

    Raises:
        DockerError: If Docker is unavailable, or another program already
            uses OMERO's port.
    """
    check_docker()
    running = running_services()
    if running >= SERVICES:
        return False
    if "omeroserver" not in running and port_open():
        raise DockerError(
            f"Port {PORT} is in use by another program (another OMERO "
            "server? `docker ps` lists those in Docker). Stop it and try "
            "again."
        )
    compose("up", "-d")
    return True


def stop() -> None:
    """Stop the stack; its data is kept."""
    check_docker()
    compose("down")


def remove() -> None:
    """Stop the stack and delete its data (all imported plates)."""
    check_docker()
    compose("down", "--volumes")
