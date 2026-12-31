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
def setup(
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
    kept.
    """
    existing = settings.read_user_config()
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
    path = settings.write_user_config(data)
    click.echo(f"Wrote {path}. Next: omero-screen doctor")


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
        return Check(
            "User config", True, f"{path} (site: {cfg.site or 'none'})"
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


def _models_in_use() -> list[str]:
    """Segmentation models a run here (on a cluster: in a job) can use."""
    from omero_screen import default_config
    from omero_screen.constants import CP3_DEFAULTS, CP4_DEFAULT

    if default_config.MODEL_OVERRIDE:
        return [default_config.MODEL_OVERRIDE]
    configured = default_config.MODEL_DICT
    models = list(configured.values())
    if "nuclei" not in configured:
        # The device default. A login node has no GPU, but its jobs do.
        cuda = settings.on_cluster()
        if not cuda:
            import torch

            cuda = torch.cuda.is_available()
        models += [CP4_DEFAULT] if cuda else CP3_DEFAULTS.values()
    return list(dict.fromkeys(models))


def _check_models_in_use() -> Check:
    """Whether the models that runs will use are already downloaded."""
    models = _models_in_use()
    absent = [m for m in models if not stock_models.model_file(m).exists()]
    sets = settings.load().section("segmentation").get("model_sets", {})
    pulls = []
    by_hand = []
    for model in absent:
        name = stock_models.model_file(model).name
        if name in stock_models.CELLPOSE4_SHA256:
            pulls.append(name)
        elif name in stock_models.MIRRORED_SHA256:
            pulls.append("stock")
        elif found := [s for s in sets if name in sets[s].get("sha256", {})]:
            pulls.append(found[0])
        else:
            by_hand.append(name)
    fixes = [
        f"Run: omero-screen models pull {name}."
        for name in dict.fromkeys(pulls)
    ]
    if by_hand:
        fixes.append(
            f"Copy {', '.join(by_hand)} into {stock_models.model_dir()}, or "
            "correct the model name."
        )
    return Check(
        "Segmentation models in use",
        not absent,
        f"not downloaded: {', '.join(absent)}"
        if absent
        else ", ".join(models),
        " ".join(fixes),
        required=False,
    )


def submit_checks() -> list[Check]:
    """The checks of ``doctor --offline`` that matter to a cluster job.

    Without the GUI, training and CellView, which a job doesn't use, and the
    compute device, which says nothing about the job's node.
    """
    return [
        _check_python(),
        _check_ice(),
        _check_config(),
        *_check_login(connect=False),
        _check_cache(),
        _check_models_in_use(),
    ]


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
@click.option(
    "--offline",
    is_flag=True,
    help="Skip the test connection to OMERO and the update check.",
)
def doctor(offline: bool) -> None:
    """Check the installation and configuration; explain any fix."""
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
        _check_models_in_use,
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
def config_show() -> None:
    """Print the settings in effect and where each came from."""
    cfg = settings.load()
    click.echo(f"user config:  {cfg.user_file or 'none'}")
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
    _pull_files(stock_models.MIRRORED_SHA256)
    click.echo(
        f"Done: the stock Cellpose 3 models are in {stock_models.model_dir()}"
    )


def _pull_files(files: dict[str, str]) -> None:
    """Fetch the Cellpose model files (name: sha256) not yet present."""
    target = stock_models.model_dir()
    for name, expected in files.items():
        dest = target / name
        if dest.exists() and stock_models.sha256(dest) == expected:
            click.echo(f"ok      {name}")
            continue
        try:
            stock_models.fetch(name, dest)
        except stock_models.ModelDownloadError as err:
            raise click.ClickException(str(err)) from err
        click.echo(f"fetched {name}")


@models.command("pull")
@click.argument("model_set")
def models_pull(model_set: str) -> None:
    """Download the Cellpose models of MODEL_SET.

    ``stock`` is the stock Cellpose 3 models (nuclei, cyto3) used when no
    models are configured; ``cpsam`` is Cellpose 4 (1.2 GB), the default on
    an NVIDIA GPU; any other name is a model set of the site profile. Files already present with the right checksum are skipped. Use
    a site set by adding ``[segmentation] model_set = "<MODEL_SET>"`` to the
    user config.
    """
    import urllib.request

    if model_set == "stock":
        _pull_stock()
        return
    if model_set in stock_models.CELLPOSE4_SHA256:
        click.echo(f"Getting Cellpose 4 ({model_set}, 1.2 GB) ...")
        _pull_files({model_set: stock_models.CELLPOSE4_SHA256[model_set]})
        return
    sets = settings.load().section("segmentation").get("model_sets", {})
    if model_set not in sets:
        raise click.ClickException(
            f"Unknown model set {model_set!r}; available: "
            f"{', '.join(['stock', 'cpsam', *sorted(sets)])}."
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
    click.echo(
        f'Done. Use it with  [segmentation] model_set = "{model_set}"  '
        f"in {settings.user_config_path()}"
    )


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
