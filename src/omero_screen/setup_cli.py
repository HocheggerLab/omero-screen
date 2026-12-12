"""``omero-screen setup | doctor | config show``: configure and check an install.

``setup`` writes the user config (site profile, OMERO user, group) and the
password to a file only the user can read. ``doctor`` checks every piece a user
needs and says how to fix what is missing. ``config show`` prints the
settings in effect and where each came from, with the password masked.
"""

from __future__ import annotations

import getpass
import importlib.util
import os
import shutil
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click

from omero_screen import install, settings, stock_models

#: Exit status of ``doctor`` when a required check fails.
DOCTOR_FAILED = 1


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def cli() -> None:
    """Configure omero-screen and check the installation."""


def _use_profile(profile: str | None) -> None:
    """Apply ``--profile`` (a no-op without it)."""
    if profile is None:
        return
    from omero_screen.config import switch_profile

    try:
        switch_profile(profile)
    except settings.ConfigError as err:
        raise click.ClickException(str(err)) from err


profile_option = click.option(
    "--profile",
    default=None,
    help="Profile (server) to use instead of the default; see `omero-screen profiles`.",
)


# --- setup -------------------------------------------------------------------


def _try_login(
    host: str, port: int | None, username: str, password: str
) -> str:
    """Connect once; return the user's default group name."""
    from omero.gateway import BlitzGateway

    conn = BlitzGateway(username, password, host=host, port=port)
    try:
        if not conn.connect():
            raise click.ClickException(
                f"Login to {host} as {username} failed: wrong user name or "
                "password, or the server is unreachable (VPN?)."
            )
        return str(conn.getGroupFromContext().getName())
    finally:
        conn.close()


def _save_password(password: str) -> Path:
    """Write the password to the default password file (owner-only)."""
    path = settings.write_password_file(
        settings.default_password_file(), password
    )
    click.echo(f"Password saved in {path} (only you can read it).")
    return path


def _choose_cache(
    requested: Path | None, current: str | None, profile: dict[str, Any]
) -> str | None:
    """The image cache folder.

    As asked; on a cluster, ask, suggesting the work directory from the site
    profile; elsewhere keep the current or default one.
    """
    if requested is not None:
        return str(requested)
    if not settings.on_cluster():
        return current
    work = settings.suggest_work_dir(profile, getpass.getuser())
    default = current or (
        str(work / "omero-cache") if work else "~/omero-cache"
    )
    return str(
        click.prompt(
            "Image cache folder (can grow to tens of GB; on a cluster, use "
            "your work or scratch space, not home)",
            default=default,
        )
    )


@cli.command()
@click.option(
    "--site",
    help="Site profile: a shipped name (e.g. sussex) or a path to a .toml.",
)
@click.option("--host", help="OMERO server, if the site profile has none.")
@click.option("--username", help="Your OMERO user name.")
@click.option(
    "--group",
    default=None,
    help="OMERO group to work in (default: your default group).",
)
@click.option(
    "--password-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Use an existing chmod-600 file holding the password.",
)
@click.option(
    "--cache",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Image cache folder (asked on a cluster).",
)
@click.option(
    "--no-verify",
    is_flag=True,
    help="Do not test the login before saving.",
)
@click.option(
    "--profile",
    "profile_name",
    default=None,
    help=(
        "Write this profile (one per OMERO server), keeping the others; "
        "default: the active profile."
    ),
)
def setup(
    profile_name: str | None,
    site: str | None,
    host: str | None,
    username: str | None,
    group: str | None,
    password_file: Path | None,
    cache: Path | None,
    no_verify: bool,
) -> None:
    """Write the user config and the OMERO password file.

    Settings already in the user config that setup doesn't ask about are
    kept. With ``--profile``, only that profile is written; the others stay.
    """
    user_config = settings.read_profiles()
    try:
        target = profile_name or settings.active_profile(user_config)
    except settings.ConfigError:
        target = None
    existing = user_config.profiles.get(target, {}) if target else {}
    sites = settings.available_sites()
    if site is None:
        site = click.prompt(
            "Site profile",
            default=existing.get("site") or (sites[0] if sites else ""),
            show_choices=True,
            type=click.Choice([*sites, "none"]) if sites else str,
        )
    site = None if site in ("none", "") else site
    profile = settings.load_site(site) if site else {}
    site_host = profile.get("omero", {}).get("host")
    port = profile.get("omero", {}).get("port")
    old_omero = existing.get("omero", {})
    host = (
        host
        or site_host
        or click.prompt(
            "OMERO server (host name)", default=old_omero.get("host")
        )
    )
    username = username or click.prompt(
        "OMERO user name", default=old_omero.get("username")
    )
    assert host and username

    if password_file is not None:
        password = settings.read_password_file(password_file)
    else:
        password = click.prompt("OMERO password", hide_input=True)

    if not no_verify:
        click.echo(f"Checking the login to {host} ...")
        default_group = _try_login(host, port, username, password)
        click.echo(f"OK: logged in; your default group is {default_group!r}.")

    if password_file is None:
        password_file = _save_password(password)

    omero = dict(old_omero)
    omero["username"] = username
    if not site_host or host != site_host:
        omero["host"] = host
    else:
        omero.pop("host", None)
    if group:
        omero["group"] = group
    omero["password_file"] = str(password_file)

    data: dict[str, Any] = {
        k: v for k, v in existing.items() if k not in ("site", "omero")
    }
    if site:
        data = {"site": site, **data}
    data["omero"] = omero
    paths = dict(data.get("paths", {}))
    cache_dir = _choose_cache(cache, paths.get("cache"), profile)
    if cache_dir:
        paths["cache"] = cache_dir
        data["paths"] = paths
    if user_config.profiled or (
        profile_name and profile_name != _flat_profile(user_config)
    ):
        assert target
        path = settings.save_profile(target, data)
        click.echo(
            f"Wrote profile {target!r} in {path}. Next: omero-screen doctor"
        )
    else:
        path = settings.write_user_config(data)
        click.echo(f"Wrote {path}. Next: omero-screen doctor")


def _flat_profile(user_config: settings.UserConfig) -> str | None:
    """The name of a flat config's one profile (None if empty)."""
    return next(iter(user_config.profiles), None)


# --- doctor ------------------------------------------------------------------


@dataclass
class Check:
    """One doctor check: a name, whether it passed, details and a fix."""

    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    required: bool = True


def _module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_version() -> Check:
    from importlib.metadata import version

    return Check("omero-screen", True, version("omero-screen"))


def _check_python() -> Check:
    v = sys.version_info
    ok = (3, 12) <= (v.major, v.minor) < (3, 15)
    return Check(
        "Python", ok, f"{v.major}.{v.minor}.{v.micro}", "Use Python 3.12-3.14."
    )


def _check_ice() -> Check:
    ok = _module("Ice")
    return Check(
        "OMERO bindings (zeroc-ice)",
        ok,
        "importable" if ok else "missing",
        "Reinstall with the ice index: see the install guide.",
    )


def _check_config() -> Check:
    path = settings.user_config_path()
    cfg = settings.load()
    if path.exists():
        where = f"profile: {cfg.profile}, " if cfg.profile else ""
        return Check(
            "User config", True, f"{path} ({where}site: {cfg.site or 'none'})"
        )
    dev = os.environ.get("HOST") and os.environ.get("USERNAME")
    return Check(
        "User config",
        bool(dev),
        "none; using a .env file / environment" if dev else f"no {path}",
        "Run: omero-screen setup",
    )


def _check_login(connect: bool) -> list[Check]:
    try:
        host, username, port, group, password = settings.login()
    except settings.ConfigError as err:
        return [
            Check("OMERO login", False, str(err), "Run: omero-screen setup")
        ]
    checks = [
        Check(
            "OMERO login",
            True,
            f"{username}@{host}" + (f":{port}" if port else ""),
        )
    ]
    if settings.password_source(username, host) == settings.LEGACY_KEYCHAIN:
        checks.append(
            Check(
                "Password",
                False,
                "in the system keychain (from an older setup)",
                "Run: omero-screen setup (moves it to a file; no more "
                "keychain prompts)",
                required=False,
            )
        )
    if not connect:
        return checks
    from omero.gateway import BlitzGateway

    conn = BlitzGateway(username, password, host=host, port=port, group=group)
    try:
        ok = bool(conn.connect())
        detail = (
            f"connected; group {conn.getGroupFromContext().getName()!r}"
            if ok
            else "login refused or server unreachable"
        )
    except Exception as err:  # noqa: BLE001
        ok, detail = False, f"{type(err).__name__}: {err}"
    finally:
        conn.close()
    checks.append(
        Check(
            "OMERO connection",
            ok,
            detail,
            "Check the VPN, then the password (omero-screen setup).",
        )
    )
    return checks


def _check_cellview() -> Check:
    path = Path(
        os.environ.get("DATABASE_PATH", "~/.cellview/cellview.duckdb")
    ).expanduser()
    if path.exists():
        return Check("CellView database", True, str(path))
    writable = os.access(
        path.parent if path.parent.exists() else Path.home(), os.W_OK
    )
    return Check(
        "CellView database",
        writable,
        f"{path} (created on first import)",
        f"Make {path.parent} writable.",
        required=False,
    )


def _check_training() -> Check:
    ok = _module("cellclass") and _module("wandb")
    missing = [m for m in ("cellclass", "wandb") if not _module(m)]
    return Check(
        "Classifier training (cellclass, W&B)",
        ok,
        "importable" if ok else f"missing: {', '.join(missing)}",
        "Only needed to train classifiers: install again without "
        "--no-training.",
        required=False,
    )


def _check_napari() -> Check:
    ok = _module("napari") and _module("qtpy")
    return Check(
        "napari and Qt",
        ok,
        "importable" if ok else "missing (a headless install has no GUI)",
        "Only needed for the napari GUI: install with OMERO_SCREEN_HEADLESS=0.",
        required=False,
    )


def _check_device() -> Check:
    try:
        import torch

        if torch.cuda.is_available():
            detail = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif torch.backends.mps.is_available():
            detail = "Apple GPU (MPS)"
        else:
            detail = "CPU only: segmentation will be slow"
        return Check("Compute device", True, detail, required=False)
    except Exception as err:  # noqa: BLE001
        return Check("Compute device", False, str(err), "Reinstall torch.")


def _check_cache() -> Check:
    cache = Path(
        os.environ.get("OMERO_SCREEN_CACHE_PATH", "~/omero-cache")
    ).expanduser()
    probe = cache if cache.exists() else Path.home()
    free_gb = shutil.disk_usage(probe).free / 1e9
    return Check(
        "Image cache",
        free_gb > 20,
        f"{cache}, {free_gb:.0f} GB free",
        "Free disk space or set [paths] cache in the user config.",
        required=False,
    )


def _check_models() -> Check:
    missing = stock_models.missing()
    target = stock_models.model_dir()
    return Check(
        "Stock Cellpose models",
        not missing,
        f"in {target}" if not missing else f"missing {', '.join(missing)}",
        "Run: omero-screen models pull stock",
        required=False,
    )


def _check_update(channel: str = "stable") -> Check:
    from importlib.metadata import version

    current = version("omero-screen")
    on = "" if channel == "stable" else f" on the {channel} channel"
    try:
        latest = install.latest_version(channel, timeout=5)
    except install.InstallError as err:
        return Check("Updates", True, f"not checked ({err})", required=False)
    newer = install.version_key(latest) > install.version_key(current)
    return Check(
        "Updates",
        not newer,
        f"{latest} available{on} (installed: {current})"
        if newer
        else f"up to date{on}",
        "Run: omero-screen self update",
        required=False,
    )


@cli.command()
@profile_option
@click.option(
    "--offline",
    is_flag=True,
    help="Skip the test connection to OMERO and the update check.",
)
def doctor(offline: bool, profile: str | None) -> None:
    """Check the installation and configuration; explain any fix."""
    _use_profile(profile)
    probes: list[Callable[[], Check | list[Check]]] = [
        _check_version,
        _check_python,
        _check_ice,
        _check_config,
        lambda: _check_login(connect=not offline),
        _check_cellview,
        _check_napari,
        _check_training,
        _check_device,
        _check_cache,
        _check_models,
    ]
    if not offline and (found := install.find()) is not None:
        probes.append(lambda: _check_update(found.channel))
    checks: list[Check] = []
    for probe in probes:
        result = probe()
        checks.extend(result if isinstance(result, list) else [result])
    failed = False
    for c in checks:
        mark = "OK  " if c.ok else ("FAIL" if c.required else "WARN")
        click.echo(f"[{mark}] {c.name}: {c.detail}")
        if not c.ok:
            click.echo(f"       fix: {c.fix}")
            failed |= c.required
    click.echo("")
    click.echo(
        "Some checks failed." if failed else "All required checks passed."
    )
    if failed:
        sys.exit(DOCTOR_FAILED)


# --- config show -------------------------------------------------------------


@cli.group()
def config() -> None:
    """Inspect the configuration."""


@config.command("show")
@profile_option
def config_show(profile: str | None) -> None:
    """Print the settings in effect and where each came from."""
    _use_profile(profile)
    cfg = settings.load()
    click.echo(f"user config:  {cfg.user_file or 'none'}")
    if cfg.profile:
        click.echo(f"profile:      {cfg.profile}")
    click.echo(f"site profile: {cfg.site or 'none'}")
    click.echo("")
    rows = settings.describe(cfg)
    for var, value, source in rows:
        click.echo(f"{var:28} = {value}   [{source}]")
    listed = {var for var, _, _ in rows}
    for var, value in sorted(os.environ.items()):
        if var.startswith("OMERO_SCREEN_") and var not in listed:
            click.echo(f"{var:28} = {value}   [environment / .env]")
    click.echo("")
    host, user = os.environ.get("HOST"), os.environ.get("USERNAME")
    click.echo(f"password: {settings.password_source(user, host)}")
    for table in ("segmentation", "features", "stitching"):
        if cfg.section(table):
            click.echo(f"[{table}] configured (site profile / user config)")


# --- profiles ----------------------------------------------------------------


@cli.command("profiles")
def profiles_list() -> None:
    """List the profiles (one per OMERO server); * marks the active one."""
    user_config = settings.read_profiles()
    if not user_config.profiles:
        click.echo("No config yet. Run: omero-screen setup")
        return
    active = settings.active_profile(user_config)
    for name in user_config.profiles:
        values = settings.profile_values(user_config, name)
        site = settings.load_site(values["site"]) if values.get("site") else {}
        host = values.get("omero", {}).get("host") or site.get(
            "omero", {}
        ).get("host", "?")
        mark = "*" if name == active else " "
        default = " (default)" if name == user_config.default else ""
        click.echo(f"{mark} {name:12} {host}{default}")
    if os.environ.get(settings.PROFILE_ENV):
        click.echo(f"(active from ${settings.PROFILE_ENV})")


@cli.command("use")
@click.argument("name")
def use(name: str) -> None:
    """Make profile NAME the default for every command.

    For a single command, use --profile NAME (or $OMERO_SCREEN_PROFILE).
    """
    try:
        settings.set_default_profile(name)
    except settings.ConfigError as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"Default profile: {name}")
    if (env := os.environ.get(settings.PROFILE_ENV)) and env != name:
        click.echo(
            f"Note: ${settings.PROFILE_ENV}={env} still wins in this shell."
        )


# --- models ------------------------------------------------------------------

#: Namespace of classifier files published to OMERO.
CLASSIFIER_NS = "omero_screen.classifier"
#: Project that published classifiers are attached to.
CLASSIFIER_PROJECT = "Classifiers"


@cli.group()
def models() -> None:
    """Get segmentation models; publish classifiers to OMERO."""


def _pull_stock() -> None:
    """Fetch the stock Cellpose 3 models used by default."""
    target = stock_models.model_dir()
    for name, expected in stock_models.MIRRORED_SHA256.items():
        dest = target / name
        if dest.exists() and stock_models.sha256(dest) == expected:
            click.echo(f"ok      {name}")
            continue
        try:
            stock_models.fetch(name, dest)
        except stock_models.ModelDownloadError as err:
            raise click.ClickException(str(err)) from err
        click.echo(f"fetched {name}")
    click.echo(f"Done: the stock Cellpose 3 models are in {target}")


@models.command("pull")
@click.argument("model_set")
def models_pull(model_set: str) -> None:
    """Download the Cellpose models of MODEL_SET.

    ``stock`` is the stock Cellpose 3 models (nuclei, cyto3) used when no
    models are configured; any other name is a model set of the site
    profile. Files already present with the right checksum are skipped. Use
    a site set by adding ``[segmentation] model_set = "<MODEL_SET>"`` to the
    user config.
    """
    if model_set == "stock":
        _pull_stock()
        return
    sets = settings.load().section("segmentation").get("model_sets", {})
    _pull_model_set(model_set, sets)
    click.echo(
        f'Done. Use it with  [segmentation] model_set = "{model_set}"  '
        f"in {settings.user_config_path()}"
    )


def _pull_model_set(model_set: str, sets: dict[str, Any]) -> None:
    """Download the files of ``model_set`` (one of ``sets``) not yet present."""
    import urllib.request

    if model_set not in sets:
        raise click.ClickException(
            f"Unknown model set {model_set!r}; available: "
            f"{', '.join(['stock', *sorted(sets)])}."
        )
    entry = sets[model_set]
    url, files = entry.get("url", ""), entry.get("sha256", {})
    if not url:
        raise click.ClickException(
            f"Model set {model_set!r} has no download URL yet: ask the site "
            "maintainer, or copy the model files into "
            f"{stock_models.model_dir()} by hand."
        )
    target = stock_models.model_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        dest = target / name
        if dest.exists() and stock_models.sha256(dest) == expected:
            click.echo(f"ok      {name}")
            continue
        partial = dest.with_suffix(".part")
        urllib.request.urlretrieve(url.format(name=name), partial)
        if stock_models.sha256(partial) != expected:
            partial.unlink()
            raise click.ClickException(f"Checksum mismatch for {name}")
        partial.replace(dest)
        click.echo(f"fetched {name}")


def _classifier_project(conn: Any) -> Any:
    """The user's Classifiers project, created if needed."""
    from omero.model import ProjectI
    from omero.rtypes import rstring

    owner = conn.getUser().getId()
    found = list(
        conn.getObjects(
            "Project",
            opts={"owner": owner},
            attributes={"name": CLASSIFIER_PROJECT},
        )
    )
    if found:
        return found[0]
    project = ProjectI()
    project.setName(rstring(CLASSIFIER_PROJECT))
    saved = conn.getUpdateService().saveAndReturnObject(project)
    return conn.getObject("Project", saved.getId().getValue())


@models.command("publish")
@click.argument(
    "model", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--replace",
    is_flag=True,
    help="Replace a published classifier of the same name.",
)
def models_publish(model: Path, replace: bool) -> None:
    """Upload a classifier (MODEL.pt and its .json sidecar) to OMERO.

    The pipeline then uses it with ``--inference <name>``, the file name
    without ``.pt``. Files are attached to your ``Classifiers`` project.
    """
    from omero.gateway import BlitzGateway

    pt = model if model.suffix == ".pt" else model.with_suffix(".pt")
    sidecar = pt.with_suffix(".json")
    for path in (pt, sidecar):
        if not path.exists():
            raise click.ClickException(
                f"{path} not found: publish the .pt written by "
                "`cellclass extract` together with its .json sidecar."
            )
    host, username, port, group, password = settings.login()
    conn = BlitzGateway(username, password, host=host, port=port, group=group)
    if not conn.connect():
        raise click.ClickException(
            f"Could not connect to {host} as {username}."
        )
    try:
        existing = [
            f
            for path in (pt, sidecar)
            for f in conn.getObjects(
                "OriginalFile", attributes={"name": path.name}
            )
        ]
        if existing and not replace:
            raise click.ClickException(
                f"A classifier named {pt.stem!r} is already published; use "
                "--replace, or choose a new name (e.g. add a version)."
            )
        if existing:
            anns = [
                a.getId()
                for a in conn.getObjects(
                    "FileAnnotation", opts={"ns": CLASSIFIER_NS}
                )
                if a.getFile().getName() in (pt.name, sidecar.name)
            ]
            if anns:
                conn.deleteObjects("FileAnnotation", anns, wait=True)
        project = _classifier_project(conn)
        for path in (pt, sidecar):
            ann = conn.createFileAnnfromLocalFile(
                str(path),
                mimetype="application/octet-stream",
                ns=CLASSIFIER_NS,
            )
            project.linkAnnotation(ann)
        click.echo(
            f"Published {pt.stem!r} to {host}. Run the pipeline with "
            f"--inference {pt.stem}"
        )
    finally:
        conn.close()


# --- server ------------------------------------------------------------------


@cli.group()
def server() -> None:
    """Run a local OMERO server in Docker, for trying omero-screen.

    OMERO.server listens on localhost:4064 and OMERO.web on
    http://localhost:4080 (login root / omero). Docker must be running.
    Load example data into it with ``omero-screen test-data``.
    """


def _server_call(action: Callable[[], Any]) -> Any:
    """Run a local-server action, turning Docker errors into CLI errors."""
    from omero_screen import local_server

    try:
        return action()
    except local_server.DockerError as err:
        raise click.ClickException(str(err)) from err


def add_local_profile(make_default: bool | None = None) -> bool:
    """Add (or refresh) the ``local`` profile for the local server.

    Other profiles are kept. ``local`` becomes the default when asked, or
    when there was no other profile.

    Returns:
        Whether ``local`` is now the default profile.
    """
    from omero_screen import local_server

    user_config = settings.read_profiles()
    others = [n for n in user_config.profiles if n != local_server.SITE]
    if make_default is None:
        make_default = not others
    password_file = settings.write_password_file(
        settings.config_dir() / "local-server-password", local_server.PASSWORD
    )
    data = dict(user_config.profiles.get(local_server.SITE, {}))
    data["site"] = local_server.SITE
    data["omero"] = {
        **data.get("omero", {}),
        "username": local_server.USERNAME,
        "password_file": str(password_file),
    }
    settings.save_profile(local_server.SITE, data, make_default=make_default)
    return settings.read_profiles().default == local_server.SITE


@server.command("start")
@click.option(
    "--use/--no-use",
    "make_default",
    default=None,
    help=(
        "Make the `local` profile the default (default: only if you have "
        "no other profile)."
    ),
)
@click.option(
    "--timeout",
    type=float,
    default=600,
    show_default=True,
    help="Seconds to wait for OMERO to accept a login.",
)
def server_start(make_default: bool | None, timeout: float) -> None:
    """Start the server; the first start downloads ~1.5 GB of images.

    Adds a `local` profile to your config; other profiles are kept.
    """
    from omero_screen import local_server

    click.echo(
        "Starting the local OMERO server (the first time downloads the images) ..."
    )
    started = _server_call(local_server.start)
    if started:
        click.echo(
            "Waiting for OMERO to accept a login (a minute or two the first time) ..."
        )
    _server_call(lambda: local_server.wait_until_ready(timeout=timeout))
    click.echo(
        f"OMERO is running: {local_server.HOST}:{local_server.PORT}, web "
        f"{local_server.WEB_URL} (login {local_server.USERNAME} / "
        f"{local_server.PASSWORD})."
    )
    if add_local_profile(make_default):
        click.echo(
            "Profile `local` is the default: omero-screen uses this server."
        )
        click.echo("Next: omero-screen test-data")
    else:
        default = settings.read_profiles().default
        click.echo(
            f"Added profile `local`; your default is still `{default}`. Use "
            "the local server with --profile local, or switch: omero-screen use local"
        )
        click.echo("Next: omero-screen test-data")


@server.command("stop")
def server_stop() -> None:
    """Stop the server; imported data is kept."""
    from omero_screen import local_server

    _server_call(local_server.stop)
    click.echo("Stopped the local OMERO server; its data is kept.")


@server.command("status")
def server_status() -> None:
    """Say which parts of the server are running."""
    from omero_screen import local_server

    running = _server_call(local_server.running_services)
    if "omeroserver" not in running:
        click.echo("Not running (start it with: omero-screen server start)")
        return
    click.echo(
        f"OMERO.server: running on {local_server.HOST}:{local_server.PORT}"
    )
    if "omeroweb" in running:
        click.echo(f"OMERO.web:    running on {local_server.WEB_URL}")
    else:
        click.echo(
            "OMERO.web:    not running (omero-screen server start adds it)"
        )


@server.command("remove")
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def server_remove(yes: bool) -> None:
    """Stop the server and delete its data, including every imported plate."""
    from omero_screen import local_server

    if not yes:
        click.confirm(
            "Delete the local OMERO server and all plates imported into it?",
            abort=True,
        )
    _server_call(local_server.remove)
    click.echo(
        "Removed the local OMERO server and its data. The Docker images stay "
        "(docker image prune removes unused ones)."
    )


# --- test-data ---------------------------------------------------------------


def _mb(n: int) -> str:
    return f"{n / 1e6:,.0f} MB"


def _list_datasets() -> None:
    """Print the datasets, with download sizes when Zenodo answers."""
    from omero_screen import test_data

    try:
        files = test_data.resolve_files()
    except test_data.TestDataError:
        files = {}
    click.echo(
        "Example data (load with the flag, e.g. omero-screen test-data --if):"
    )
    for ds in test_data.DATASETS.values():
        if not ds.bundles:
            size = "coming soon"
        elif files and all(b in files for b in ds.bundles):
            size = _mb(sum(files[b].size for b in ds.bundles))
        else:
            size = ""
        plates = f"{len(ds.bundles)} plates" if ds.bundles else ""
        click.echo(f"  --{ds.name:<6} {ds.title}")
        click.echo(f"  {'':8} {', '.join(x for x in (plates, size) if x)}")
    click.echo(f"Source: https://doi.org/{test_data.CONCEPT_DOI}")


def _require_local_server() -> None:
    from omero_screen import local_server

    running = _server_call(local_server.running_services)
    if "omeroserver" not in running:
        raise click.ClickException(
            "The local OMERO server is not running; start it with: "
            "omero-screen server start"
        )
    if not local_server.can_login():
        raise click.ClickException(
            "The local OMERO server is starting but does not accept logins "
            "yet; wait a minute and try again (omero-screen server start "
            "waits for it)."
        )


def _download_bundles(remotes: list[Any]) -> list[Path]:
    """Download with one progress bar over all files."""
    import threading

    from omero_screen import test_data

    dest = test_data.download_dir()
    needed = test_data.free_space_needed(remotes)
    # Room for the downloads plus one unpacked plate (zips barely compress TIFFs).
    room = needed + 2 * max(r.size for r in remotes)
    if test_data.disk_free(dest) < room:
        raise click.ClickException(
            f"Not enough disk space in {dest}: need about {_mb(room)}, "
            f"{_mb(test_data.disk_free(dest))} free."
        )
    lock = threading.Lock()
    total = sum(r.size for r in remotes)
    with click.progressbar(
        length=total, label=f"Downloading {_mb(total)}", file=sys.stderr
    ) as bar:

        def progress(n: int) -> None:
            with lock:
                bar.update(n)

        try:
            return test_data.download_all(remotes, dest, progress=progress)
        except test_data.TestDataError as err:
            raise click.ClickException(str(err)) from err


def _remove_test_data(chosen: list[Any], yes: bool) -> None:
    """``test-data --remove``: delete demo plates and what was made from them."""
    from omero_screen import local_server, test_data
    from omero_screen.config import switch_profile

    _require_local_server()
    names = (
        [test_data.plate_name(b) for ds in chosen for b in ds.bundles]
        if chosen
        else None
    )
    with test_data.connect() as conn:
        demo = test_data.find_demo(conn, names)
        if not demo.plates:
            click.echo(
                "No example plates to remove (they live in the screens "
                f"{', '.join(test_data.DEMO_SCREENS)})."
            )
            return
        click.echo(
            f"On the local server ({local_server.HOST}:{local_server.PORT}), "
            "this deletes:"
        )
        for plate_id, name in sorted(demo.plates.items()):
            click.echo(f"  plate {plate_id:>6}  {name}")
        if demo.datasets:
            click.echo(
                f"  {len(demo.datasets)} pipeline dataset(s) in project Screens"
            )
        click.echo("  and their zarr cache and CellView rows (profile local).")
        if not yes:
            click.confirm("Delete them?", abort=True)
        test_data.delete_demo(conn, demo)
    if local_server.SITE in settings.read_profiles().profiles:
        switch_profile(local_server.SITE)
        # A .env or exported variable can override the profile; plate IDs
        # repeat across servers, so only clear caches that are the local
        # server's.
        if test_data.settings_target_local_server():
            test_data.clear_cache(demo.plates)
            test_data.clear_cellview(demo.plates)
        else:
            click.echo(
                "Kept the zarr cache and CellView rows: the settings in effect "
                "point at another OMERO server (check .env / environment)."
            )
    removed = set(demo.plates.values())
    flags = [
        f"--{ds.name}"
        for ds in test_data.DATASETS.values()
        if removed & {test_data.plate_name(b) for b in ds.bundles}
    ]
    click.echo(
        f"Removed {len(demo.plates)} plate(s). Load them again with "
        f"omero-screen test-data {' '.join(flags)}"
    )


@cli.command("test-data")
@click.option(
    "--if", "if_", is_flag=True, help="Immunofluorescence screen (3 plates)."
)
@click.option(
    "--4i", "four_i", is_flag=True, help="4i plate, two staining rounds."
)
@click.option("--track", is_flag=True, help="Live-cell tracking plate.")
@click.option(
    "--remove",
    is_flag=True,
    help=(
        "Delete the example plates (those of the flags given, else all) "
        "and their results, to start again."
    ),
)
@click.option("--yes", is_flag=True, help="With --remove: do not ask first.")
def test_data_cmd(
    if_: bool, four_i: bool, track: bool, remove: bool, yes: bool
) -> None:
    """Load example plates from Zenodo into the local OMERO server.

    Without a flag, lists the datasets and their sizes. Downloads are kept
    in ~/.cache/omero-screen/test-data, so a re-run does not fetch them
    again; plates already on the server are skipped. Needs the local server
    (omero-screen server start).

    --remove deletes example plates again: only plates in the screen
    "OmeroScreen demo" on the local server, never another server, together
    with the pipeline's datasets for them, their zarr cache and their
    CellView rows (of the `local` profile).
    """
    from omero_screen import local_server, test_data

    chosen = [
        test_data.DATASETS[name]
        for name, flag in (("if", if_), ("4i", four_i), ("track", track))
        if flag
    ]
    if remove:
        _remove_test_data(chosen, yes)
        return
    if not chosen:
        _list_datasets()
        return
    for ds in chosen:
        if not ds.bundles:
            click.echo(f"--{ds.name}: not published yet; skipped.")
    chosen = [ds for ds in chosen if ds.bundles]
    if not chosen:
        return
    _require_local_server()
    if local_server.SITE not in settings.read_profiles().profiles:
        add_local_profile()

    local = settings.load(profile=local_server.SITE)
    model_set = local.section("segmentation").get("model_set")
    if model_set:
        click.echo(f"Segmentation models ({model_set}):")
        _pull_model_set(
            model_set, local.section("segmentation").get("model_sets", {})
        )

    try:
        files = test_data.resolve_files()
    except test_data.TestDataError as err:
        raise click.ClickException(str(err)) from err
    bundles = [b for ds in chosen for b in ds.bundles]
    screen_of = {b: ds.screen for ds in chosen for b in ds.bundles}
    missing = [b for b in bundles if b not in files]
    if missing:
        raise click.ClickException(
            f"Not in the Zenodo record: {', '.join(missing)}. Update "
            "omero-screen (omero-screen self update)."
        )

    loaded: dict[str, int] = {}
    with test_data.connect() as conn:
        todo = []
        for bundle in bundles:
            plate = test_data.find_plate(conn, test_data.plate_name(bundle))
            # The pipeline deletes metadata.xlsx once parsed, so a plate in
            # the screen counts as loaded with or without it.
            if plate is not None:
                loaded[test_data.plate_name(bundle)] = plate.getId()
                click.echo(
                    f"Already on the server: {plate.getName()} (ID {plate.getId()})"
                )
            else:
                todo.append(bundle)
    if todo:
        paths = _download_bundles([files[b] for b in todo])
        for index, path in enumerate(paths, 1):
            name = test_data.plate_name(path.name)
            try:
                with test_data.workdir() as tmp:
                    plate_dir = test_data.extract(path, Path(tmp))
                    with test_data.connect() as conn:
                        plate = test_data.find_plate(conn, name)
                    if plate is None:
                        click.echo(
                            f"Importing {name} ({index}/{len(paths)}, a few "
                            "minutes each) ..."
                        )
                        test_data.import_plate(plate_dir, screen_of[path.name])
                    with test_data.connect() as conn:
                        plate = test_data.find_plate(conn, name)
                        if plate is None:
                            raise test_data.TestDataError(
                                f"{name} was imported but is not on the server."
                            )
                        if not test_data.has_metadata(plate):
                            test_data.attach_metadata(
                                conn, plate, plate_dir / "metadata.xlsx"
                            )
                        loaded[name] = plate.getId()
            except (test_data.TestDataError, zipfile.BadZipFile) as err:
                raise click.ClickException(str(err)) from err
            click.echo(f"Loaded {name} (ID {loaded[name]})")

    with test_data.connect() as conn:
        for ds in chosen:
            test_data.tag_screen(conn, ds.screen)
    click.echo(
        f"\nBrowse the plates at {local_server.WEB_URL} (login "
        f"{local_server.USERNAME} / {local_server.PASSWORD}):"
    )
    for ds in chosen:
        click.echo(f"  Screen '{ds.screen}'")
        for name in (test_data.plate_name(b) for b in ds.bundles):
            click.echo(f"    {loaded[name]:>6}  {name}")
    flag = (
        ""
        if settings.read_profiles().default == local_server.SITE
        else " --profile local"
    )
    click.echo("Next:")
    for ds in chosen:
        ids = [loaded[test_data.plate_name(b)] for b in ds.bundles]
        for line in test_data.next_steps(ds.name, ids, flag):
            click.echo(f"  {line}")
    click.echo(
        f"Downloads are kept in {test_data.download_dir()}; delete them when "
        "you are done."
    )


# --- self --------------------------------------------------------------------


@cli.group("self")
def self_group() -> None:
    """Update or uninstall an install made by install.sh."""


def _require_install() -> install.Install:
    found = install.find()
    if found is None:
        raise click.ClickException(
            "This omero-screen was not installed with install.sh. In a source "
            "checkout, update with: git pull && uv sync --dev"
        )
    return found


@self_group.command("update")
@click.option(
    "--version",
    "version",
    default=None,
    help="Install this release (e.g. 0.8.27) instead of the latest; an "
    "older one rolls back.",
)
@click.option(
    "--channel",
    type=click.Choice(install.CHANNELS),
    default=None,
    help="Switch channel: stable (releases) or beta (also pre-releases with "
    "features still being tested). Default: the install's channel.",
)
@click.option(
    "--check", is_flag=True, help="Only report whether an update exists."
)
def self_update(version: str | None, channel: str | None, check: bool) -> None:
    """Install the latest release; settings and data are kept.

    Stays on the install's channel (stable unless installed with --beta).
    The previous release stays on disk for a quick rollback with
    --version; older ones are removed.
    """
    import subprocess
    import tempfile
    from importlib.metadata import version as installed_version

    found = _require_install()
    current = installed_version("omero-screen")
    if channel is None:
        beta_pin = version is not None and install.is_beta(version)
        channel = "beta" if beta_pin else found.channel
    switching = channel != found.channel
    if version is None:
        try:
            latest = install.latest_version(channel)
        except install.InstallError as err:
            raise click.ClickException(str(err)) from err
        newer = install.version_key(latest) > install.version_key(current)
        on = "" if channel == "stable" else f" on the {channel} channel"
        if check:
            click.echo(
                f"Update available{on}: {latest} (installed: {current})"
                if newer or switching
                else f"Up to date{on} ({current})."
            )
            return
        if not newer and not switching:
            click.echo(f"Up to date{on} ({current}).")
            return
        if switching:
            older = install.version_key(latest) < install.version_key(current)
            click.echo(
                f"Switching from the {found.channel} to the {channel} "
                f"channel: {latest}"
                + (f" (older than {current}: a rollback)" if older else "")
            )
        version = latest
    elif check:
        raise click.UsageError("--check and --version do not go together.")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            script = install.download_installer(Path(tmp) / "install.sh")
        except install.InstallError as err:
            raise click.ClickException(str(err)) from err
        env = {
            **os.environ,
            **install.installer_env(found, version, channel),
        }
        result = subprocess.run(["sh", str(script)], env=env, check=False)
    if result.returncode:
        raise click.ClickException(
            f"The installer failed (exit {result.returncode}); {current} is "
            "still installed."
        )


@self_group.command("uninstall")
@click.option(
    "--purge",
    is_flag=True,
    help="Also delete the settings and the password file.",
)
@click.option("--yes", "-y", is_flag=True, help="Do not ask to confirm.")
def self_uninstall(purge: bool, yes: bool) -> None:
    """Remove omero-screen and its commands.

    Your CellView database, image cache and Cellpose models are never
    deleted; the uninstaller says where they are.
    """
    found = _require_install()
    what = f"omero-screen in {found.home} and its commands in {found.bin_dir}"
    if purge:
        what += f", your settings in {settings.config_dir()} and your password"
    if not yes:
        click.confirm(f"Remove {what}?", abort=True)
    script = found.installer
    if not script.is_file():
        raise click.ClickException(
            f"{script} is missing; run the uninstaller from the web: curl -LsSf "
            f"{install.INSTALLER_URL} | sh -s -- --uninstall"
        )
    args = ["sh", str(script), "--uninstall", *(["--purge"] if purge else [])]
    env = {**os.environ, **install.installer_env(found, None)}
    # Replace this process: the script deletes the venv it runs from.
    os.execvpe("sh", args, env)


def run(argv: list[str]) -> None:
    """Run a subcommand (used by the ``omero-screen`` entry point)."""
    cli.main(args=argv, prog_name="omero-screen")
