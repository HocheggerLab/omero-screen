"""Configuration and Logging Utilities for OMERO Screen.

This module provides utilities for loading, validating, and managing environment
variables and logging configuration for the OMERO Screen application. It supports
loading environment variables from .env files (with environment-specific
overrides), validates required variables, and configures logging on top of
`loguru` with support for both a Rich-rendered console sink and a rotating file
sink.

Logging architecture (loguru):
    - There is a single global `loguru` logger. Modules use it directly via
      ``from loguru import logger`` — there is no per-module logger and no
      ``get_logger`` seam. Because the logger is one process-global object, a
      single ``configure_logging()`` call governs logging for the whole process.
    - Configuration happens **once, at an application entry point** (a CLI
      ``main()`` or, for napari, a widget factory), never as an import side
      effect. Library packages (omero-utils, omero-screen-plots) simply emit;
      they don't configure or disable loguru, so their records flow into
      whatever sinks the application set up.
    - Production defaults are baked in (rotating file sink at INFO, console
      off); ``OMERO_SCREEN_LOG_LEVEL`` / ``OMERO_SCREEN_LOG_FILE`` provide
      optional overrides, read at call time (argument > env var > default).
    - Third-party stdlib logging (omero, cellpose, numba, matplotlib, fontTools)
      is redirected into loguru via an `InterceptHandler` on the stdlib root,
      except in plugin mode (napari) where the host owns the root.

Main Functions:
    - set_env_vars: Loads environment variables from .env files or the environment.
    - configure_logging: Configures the global loguru logger (call once at an
      entry point). ``configure_logging_once`` is the idempotent variant for
      activation points that may fire repeatedly (e.g. napari widgets).
    - is_level_enabled: Guard for expensive, level-gated computation.
    - get_console: Returns the shared Rich console.
    - getenv_as_bool / getenv_as_int: Parse typed environment variables.

Attributes:
    project_root (Path): The root directory of the project, used to locate .env files.

Nothing is required at import; a missing OMERO login is reported by
:func:`omero_screen.settings.login` when a connection is made.
"""

import hashlib
import logging
import os
import socket
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from loguru import logger as _loguru_logger
from rich.console import Console
from rich.logging import RichHandler

# Define project_root at module level
project_root = Path(__file__).parent.parent.parent.resolve()

# Environment variable listing what set_env_vars() filled in, as
# ``NAME:digest`` pairs, so that a later load can tell those values from the
# user's own. It lives in the environment, not in a module variable, because
# child processes (a notebook server, a job) inherit the filled-in values too.
_LOADED_VAR = "_OMERO_SCREEN_LOADED"

# The .env file the last set_env_vars() read, if any (shown by ``doctor``).
loaded_env_file: Path | None = None

# Whether configure_logging() has run in this process.
_CONFIGURED = False

# Built-in defaults (production-safe): logging works with zero env/config.
_DEFAULT_LEVEL = "INFO"
_DEFAULT_LOG_FILE = "logs/app.log"

# Default loguru format for the file sink (the console sink delegates rendering
# to Rich). ``{name}``/``{line}`` are auto-derived by loguru from the call site.
_LOGURU_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} | {message}"
)

# Global console instance
_console: Console = Console()


def find_project_root() -> Path:
    """Find the project root directory using multiple strategies.

    Returns:
        Path to the project root directory.
    """
    # Strategy 1: Check for explicit override
    if override := os.environ.get("OMERO_SCREEN_PROJECT_ROOT"):
        override_path = Path(override)
        if override_path.exists():
            return override_path.resolve()

    # Strategy 2: Look for git repository root from current working directory
    current = Path.cwd()
    while current != current.parent:
        if (current / ".git").exists():
            return current
        current = current.parent

    # Strategy 3: Look for common project markers from current working directory
    current = Path.cwd()
    while current != current.parent:
        # Look for project indicators
        if any(
            (current / marker).exists()
            for marker in [
                "pyproject.toml",
                "uv.lock",
                "CLAUDE.md",
                "packages",
            ]
        ):
            return current
        current = current.parent

    # Strategy 4: Traditional approach (relative to this file)
    # This works for development but may fail for installed packages
    file_based_root = Path(__file__).parent.parent.parent.resolve()
    if file_based_root.name != "site-packages":  # Avoid site-packages
        return file_based_root

    # Strategy 5: Fallback to current working directory
    return Path.cwd()


def is_release() -> bool:
    """Whether this is a release installed by ``install.sh``.

    The installer unpacks a release in ``<home>/<tag>/`` and syncs it there,
    so it looks like a checkout; what tells it apart is the installer's
    manifest (or ``current`` link) in ``<home>``. A git checkout, a Docker
    image or a plain package install is not a release.
    """
    from omero_screen import install

    return (
        not (project_root / ".git").exists()
        and install.find(project_root / ".venv") is not None
    )


def install_kind() -> str:
    """``"release"``, ``"development checkout"`` or ``"package"``."""
    if is_release():
        return "release"
    if (project_root / ".git").exists():
        return "development checkout"
    return "package"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:8]


def _forget_loaded() -> None:
    """Remove the variables an earlier load filled in, unless changed since."""
    for item in os.environ.pop(_LOADED_VAR, "").split(","):
        name, _, digest = item.partition(":")
        if name in os.environ and _digest(os.environ[name]) == digest:
            del os.environ[name]


def _pop_desktop_login() -> dict[str, str]:
    """Take out ``USERNAME`` / ``HOST`` set by the system, not by the user.

    Linux desktops and Windows export ``USERNAME`` (the login name) and tcsh
    exports ``HOST`` (this machine), which says nothing about OMERO. They
    must not beat the OMERO login in a ``.env`` file or the user config. A
    ``USERNAME`` given together with a ``HOST`` is the user's own.

    Returns:
        The removed variables, to put back if nothing else sets them.
    """
    system: dict[str, str] = {}
    if os.environ.get("HOST") == socket.gethostname():
        system["HOST"] = os.environ.pop("HOST")
    username = os.environ.get("USERNAME")
    login = os.environ.get("LOGNAME") or os.environ.get("USER")
    if login is None and os.name == "nt":
        login = username
    if username and username == login and "HOST" not in os.environ:
        system["USERNAME"] = os.environ.pop("USERNAME")
    return system


def switch_env(env: str) -> None:
    """Load the ``.env.{env}`` configuration in place of the current one.

    Package imports call :func:`set_env_vars` with the default environment
    before a CLI has parsed ``--env``. :func:`set_env_vars` first removes
    what the earlier load filled in, so nothing that only the first file sets
    (e.g. a development ``DATABASE_PATH``) is left behind.

    Args:
        env: Environment name, e.g. ``"production"``.
    """
    os.environ["ENV"] = env
    set_env_vars()


def _find_env_file() -> Path | None:
    """The ``.env.{ENV}`` (or ``.env``) file to read, if any.

    A release reads one only on request: from ``OMERO_SCREEN_PROJECT_ROOT``,
    or the ``.env.{ENV}`` named by ``--env`` / ``ENV``. Otherwise running it
    inside a checkout, or any repository with a ``.env`` file, would silently
    change its server and database.
    """
    requested = os.environ.get("ENV")
    env = (requested or "development").lower()
    names = [f".env.{env}", ".env"]

    # Candidate roots to search, in priority order:
    #   1. explicit OMERO_SCREEN_PROJECT_ROOT override
    #   2. cwd-based discovery (find_project_root) — local config wins
    #   3. the package-relative root as a fallback
    # The package-relative fallback lets importing omero-screen (or CellView)
    # as a library from *another* repository — e.g. an analysis notebook in a
    # different checkout — still load our .env.{env}. Without it,
    # find_project_root() resolves to that other repo and the configuration is
    # silently missed.
    roots: list[Path] = []
    if override := os.environ.get("OMERO_SCREEN_PROJECT_ROOT"):
        override_path = Path(override)
        if override_path.exists():
            roots.append(override_path.resolve())
    release = is_release()
    if release and not roots:
        if not requested:
            return None
        names = [f".env.{env}"]  # what was asked for, not a stray .env
    if not (release and roots):
        roots.append(find_project_root())
        # ``project_root`` is the module-level package-relative root.
        if project_root.name != "site-packages":
            roots.append(project_root)

    for root in roots:
        for name in names:
            if (root / name).exists():
                return root / name
    return None


def set_env_vars() -> None:
    """Fill unset environment variables from the configuration files.

    Reads the first ``.env.{ENV}`` (or ``.env``) found (``ENV`` defaults to
    ``development``; a release reads one only on request, see
    :func:`_find_env_file`), then fills any variable still unset from the site
    profile and user config (:mod:`omero_screen.settings`). Variables the user
    set in the environment always win. Calling it again starts over: what an
    earlier call filled in, in this process or its parent, is dropped first,
    so a changed ``ENV`` takes full effect.

    Nothing is required at import: CellView and the plots work offline, and a
    missing OMERO login is reported when a connection is made
    (:func:`omero_screen.settings.login`).
    """
    global loaded_env_file

    _forget_loaded()
    system = _pop_desktop_login()
    before = set(os.environ)
    loaded_env_file = _find_env_file()
    if loaded_env_file is not None:
        load_dotenv(loaded_env_file, override=False)
    _apply_user_settings()
    os.environ[_LOADED_VAR] = ",".join(
        f"{name}:{_digest(value)}"
        for name, value in os.environ.items()
        if name not in before
    )
    for name, value in system.items():
        os.environ.setdefault(name, value)


def _apply_user_settings() -> None:
    """Fill unset variables from the site profile and user config."""
    from omero_screen import settings

    try:
        settings.apply()
    except (settings.ConfigError, OSError, ValueError) as err:
        _loguru_logger.warning(f"Ignoring the omero-screen user config: {err}")


# Third-party loggers we keep quiet (their records are intercepted into loguru).
_NOISY_LIBRARIES = ("omero", "cellpose", "numba", "matplotlib", "fontTools")


class _InterceptHandler(logging.Handler):
    """Stdlib handler that forwards every record into loguru.

    Installed on the stdlib root logger (standalone mode only) so that
    third-party libraries logging via the standard library are rendered through
    our loguru sinks with consistent formatting. This is the canonical loguru
    recipe (see the loguru docs, "Entirely compatible with standard logging").
    """

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        # Map the stdlib level to a loguru level name, falling back to the
        # numeric level if loguru doesn't know the name.
        try:
            level: str | int = _loguru_logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Walk back out of the logging machinery so the originating module,
        # function and line are reported rather than this handler.
        frame: Any = logging.currentframe()
        depth = 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        _loguru_logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def configure_logging(
    *,
    level: str | None = None,
    console: bool = False,
    log_file: str | None = None,
    diagnose: bool = False,
    plugin: bool = False,
) -> None:
    """Configure the global loguru logger for an application entry point.

    Call this ONCE, explicitly, from an application's ``main()`` (or, for the
    napari plugin, from the top-level widget — see ``configure_logging_once``).
    Libraries must never call it. Because loguru's ``logger`` is a single
    process-global object, this one call governs logging for every module in
    every package in the process.

    Production defaults (zero config required): a rotating **file** sink at
    INFO, **console off** (the Rich progress display / panels are the user
    channel — a console log sink would corrupt them). Calling it again simply
    re-applies the configuration (``logger.remove()`` first), so it is safe to
    call from an idempotent widget hook.

    Resolution precedence for ``level``/``log_file`` is **argument > env var >
    default** (env vars ``OMERO_SCREEN_LOG_LEVEL`` / ``OMERO_SCREEN_LOG_FILE``,
    read here at call time — never at import).

    Args:
        level: Minimum level (e.g. ``"DEBUG"``). Falls back to
            ``OMERO_SCREEN_LOG_LEVEL`` then ``"INFO"``.
        console: Add a Rich console sink (sharing ``progress.py``'s ``Console``).
            Off by default; turn on for ``--verbose`` / interactive debugging.
        log_file: File-sink path. Falls back to ``OMERO_SCREEN_LOG_FILE`` then
            ``logs/app.log``. ``"none"``/``"off"``/``""`` disables the file sink.
        diagnose: loguru variable-value tracebacks. Off in production (can leak
            values/secrets into the log); on for ``--verbose``.
        plugin: When embedded in a host that owns the stdlib root logger
            (napari), skip installing the stdlib InterceptHandler.
    """
    global _CONFIGURED

    level = (
        level or os.getenv("OMERO_SCREEN_LOG_LEVEL") or _DEFAULT_LEVEL
    ).upper()
    if log_file is None:
        log_file = os.getenv("OMERO_SCREEN_LOG_FILE", _DEFAULT_LOG_FILE)

    # Drop loguru's default stderr sink (and anything from a prior call).
    _loguru_logger.remove()

    # File sink (production default) — native rotation/retention; enqueue makes
    # it safe for the pipeline's worker threads.
    if log_file and log_file.strip().lower() not in ("none", "off", ""):
        log_path = Path(log_file)
        if not log_path.is_absolute():
            log_path = project_root / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _loguru_logger.add(
            str(log_path),
            level=level,
            format=_LOGURU_FILE_FORMAT,
            rotation="10 MB",
            retention=5,
            enqueue=True,
            backtrace=False,
            diagnose=diagnose,
        )

    # Console sink (opt-in) — reuse progress.py's shared Rich Console so logs
    # and the live progress display don't clobber each other.
    if console:
        _loguru_logger.add(
            RichHandler(console=get_console()),
            level=level,
            format="{message}",
            backtrace=False,
            diagnose=diagnose,
        )

    # Redirect third-party stdlib logging into loguru — unless a host (napari)
    # owns the root logger, in which case leave it alone.
    if not plugin:
        logging.basicConfig(
            handlers=[_InterceptHandler()], level=0, force=True
        )
    for lib in _NOISY_LIBRARIES:
        logging.getLogger(lib).setLevel(logging.WARNING)

    _CONFIGURED = True


def configure_logging_once(**kwargs: Any) -> None:
    """Configure logging only if no entry point has configured it yet.

    For activation points that may fire repeatedly and aren't the sole entry
    (e.g. a napari widget ``__init__``): the first call configures, later calls
    are no-ops, and an earlier explicit ``configure_logging()`` from a ``main()``
    always wins.
    """
    if not _CONFIGURED:
        configure_logging(**kwargs)


def get_console() -> Console:
    """Get the global console.

    Returns:
        Rich console
    """
    return _console


def is_level_enabled(level: str = "DEBUG") -> bool:
    """Return whether any configured sink would emit at ``level``.

    loguru has no public ``isEnabledFor``; this inspects the active sinks'
    minimum level. Use it to guard expensive, level-gated computation (e.g.
    building a diagnostic string only when DEBUG logging is on). Falls back to
    ``True`` if the level can't be determined, so guarded work is never wrongly
    skipped.

    Args:
        level: loguru level name (default ``"DEBUG"``).
    """
    try:
        # ``_core.min_level`` is the lowest level across active sinks (loguru
        # internal; not in the public type stub).
        core = _loguru_logger._core  # ty: ignore[unresolved-attribute]
        return bool(core.min_level <= _loguru_logger.level(level).no)
    except (AttributeError, ValueError):
        return True


def getenv_as_int(name: str, default: int) -> int:
    """Get the integer value of an environment variable, stripping comments.

    Args:
        name: Name of variable
        default: Default value
    Returns:
        Integer value or default if parsing fails
    """
    value = os.getenv(name)
    if value is None:
        return default

    # Remove inline comments and whitespace
    value = value.split("#")[0].strip()

    try:
        return int(value)
    except ValueError:
        return default


def getenv_as_bool(name: str, default: bool = False) -> bool:
    """Get the boolean value of an environment variable.

    Args:
        name: Name of variable
        default: Default value
    Returns:
        True if the variable has value {true, 1, yes} (case insensitive)
    """
    v = os.getenv(name)
    if v is None:
        return default
    v = v.split("#")[0].strip()
    return v.lower() in ["true", "1", "yes"]
