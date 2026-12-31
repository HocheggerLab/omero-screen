"""``omero-screen submit``: run plates as SLURM jobs, one job per plate.

The command takes every option of the pipeline command: they are the same
Click objects, so an option added to the pipeline works here without any
change. What the user typed is written into the job script; everything else
keeps the pipeline's default.

SLURM defaults come from the ``[cluster]`` table of the site profile and the
user config (see :class:`Cluster`). The job script is passed to ``sbatch`` on
stdin, so nothing is left behind but the job's log.
"""

from __future__ import annotations

import getpass
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import click
from click.core import ParameterSource

from bin.run_omero_screen import (
    TRACK_DEFAULT_MODEL,
    ArgparseCompatCommand,
    check_options,
)
from bin.run_omero_screen import cli as pipeline
from omero_screen import settings

#: One line of Python that fails unless the GPU can be used.
GPU_TEST = 'import torch; torch.rand(5, 3).to("cuda")'


@dataclass(frozen=True)
class Cluster:
    """SLURM settings: the ``[cluster]`` table, then the command line.

    Attributes:
        partition: Partition (job class); None is the cluster's default.
        gpu: Whether to request a GPU.
        gres: What to request for a GPU (``--gres``).
        memory_gb: Memory in GB.
        hours: Time limit in hours.
        threads: CPU threads.
        email: Address for the end/failure e-mail; None sends none.
        mail_type: SLURM ``--mail-type``.
        sbatch_options: More ``sbatch`` options, e.g. ``["--account=lab"]``.
    """

    partition: str | None = None
    gpu: bool = True
    gres: str = "gpu"
    memory_gb: int = 32
    hours: int = 24
    threads: int = 1
    email: str | None = None
    mail_type: str = "END,FAIL"
    sbatch_options: tuple[str, ...] = ()

    @classmethod
    def resolve(
        cls, table: Mapping[str, Any], overrides: Mapping[str, Any]
    ) -> Cluster:
        """Combine the ``[cluster]`` table with the options given.

        ``mail_domain`` in the table (site profile) gives the address
        ``<login name>@<mail_domain>`` when no ``email`` is set.

        Args:
            table: The ``[cluster]`` table.
            overrides: Command-line values; None means not given.

        Raises:
            settings.ConfigError: If a value has the wrong type.
        """
        values = {k: v for k, v in table.items() if k in _CONFIG_TYPES}
        for key, value in values.items():
            expected = _CONFIG_TYPES[key]
            # bool is an int in Python: `hours = true` must not pass.
            if not isinstance(value, expected) or (
                expected is int and isinstance(value, bool)
            ):
                raise settings.ConfigError(
                    f"[cluster] {key} = {value!r} should be of type "
                    f"{expected.__name__}."
                )
        if "sbatch_options" in values:
            values["sbatch_options"] = tuple(
                str(option) for option in values["sbatch_options"]
            )
        if not values.get("email") and (domain := table.get("mail_domain")):
            values["email"] = f"{getpass.getuser()}@{domain}"
        values |= {k: v for k, v in overrides.items() if v is not None}
        return cls(**values)

    def directives(self, plate_id: int) -> list[str]:
        """The ``sbatch`` options of the job for one plate."""
        options = [
            f"--job-name=os{plate_id}",
            f"--output=os{plate_id}.%j.out",
        ]
        if self.partition:
            options.append(f"--partition={self.partition}")
        if self.email:
            options.append(f"--mail-user={self.email}")
            options.append(f"--mail-type={self.mail_type}")
        options.append(f"--mem={self.memory_gb}G")
        options.append(f"--time={self.hours}:00:00")
        if self.threads > 1:
            options.append(f"--ntasks={self.threads}")
        if self.gpu:
            options.append(f"--gres={self.gres}")
        return [*options, *self.sbatch_options]


_CONFIG_TYPES: dict[str, type] = {
    "partition": str,
    "gpu": bool,
    "gres": str,
    "memory_gb": int,
    "hours": int,
    "threads": int,
    "email": str,
    "mail_type": str,
    "sbatch_options": list,
}


def _quote(value: str) -> str:
    """Shell-quote ``value``; refuse line breaks, which end a directive."""
    if any(char in value for char in "\n\r\0"):
        raise click.ClickException(f"Line break in {value!r}.")
    return shlex.quote(value)


def job_script(
    plate_id: int, options: list[str], cluster: Cluster, venv_bin: Path
) -> str:
    """The job script for one plate.

    Args:
        plate_id: OMERO plate ID.
        options: Pipeline options, as separate arguments.
        cluster: SLURM settings.
        venv_bin: Folder with the ``python`` and ``omero-screen`` to run.
    """
    python = _quote(str(venv_bin / "python"))
    command = " ".join(
        _quote(arg)
        for arg in (str(venv_bin / "omero-screen"), str(plate_id), *options)
    )
    # A login shell (-l), as users' cluster set-up is often in their profile.
    lines = ["#!/bin/bash -l"]
    lines += [f"#SBATCH {_quote(o)}" for o in cluster.directives(plate_id)]
    lines += [
        f"# Written by omero-screen submit {version('omero-screen')}",
        "set -e",
        'msg() { echo "$(date "+[%F %T]") $*"; }',
        f'msg "Plate {plate_id} on $(hostname)"',
    ]
    if cluster.gpu:
        lines += [
            f"if ! {python} -c {_quote(GPU_TEST)}; then",
            '  msg "No usable GPU on $(hostname): not running the plate" >&2',
            "  exit 1",
            "fi",
        ]
    # The job ends with the pipeline's own exit status, so SLURM reports (and
    # e-mails) a failed run as FAILED.
    lines += [f"msg {_quote(command)}", command, 'msg "Done"']
    return "\n".join(lines) + "\n"


def pipeline_options(ctx: click.Context) -> list[str]:
    """The pipeline options given on the command line, as arguments again.

    Files are made absolute. Values are joined with ``=``, so one starting
    with ``-`` stays a value.
    """
    arguments: list[str] = []
    for param in _pipeline_params():
        name = param.name or ""
        if (
            not isinstance(param, click.Option)
            or ctx.get_parameter_source(name) != ParameterSource.COMMANDLINE
        ):
            continue
        value = ctx.params[name]
        flag = max(param.opts, key=len)
        if param.is_flag:
            arguments.append(
                flag if value else max(param.secondary_opts, key=len)
            )
            continue
        for item in value if param.multiple else (value,):
            if isinstance(param.type, click.Path):
                item = os.path.abspath(item)
            arguments.append(f"{flag}={item}")
    return arguments


def _pipeline_params() -> list[click.Parameter]:
    """The pipeline's parameters, without ``--version``."""
    return [p for p in pipeline.params if p.expose_value]


def _job_options() -> list[click.Option]:
    """The options of the SLURM job itself."""
    return [
        click.Option(
            ["--partition", "--class"],
            help="Partition (job class) [default: [cluster] partition, else "
            "the cluster's own default].",
        ),
        click.Option(
            ["--gpu/--no-gpu"],
            default=None,
            help="Request a GPU [default: [cluster] gpu, else yes].",
        ),
        click.Option(
            ["-m", "--memory", "memory_gb"],
            type=click.IntRange(min=1),
            help="Memory in GB [default: [cluster] memory_gb, else 32].",
        ),
        click.Option(
            ["--hours"],
            type=click.IntRange(min=1),
            help="Time limit in hours [default: [cluster] hours, else 24].",
        ),
        click.Option(
            ["-t", "--threads"],
            type=click.IntRange(min=1),
            help="CPU threads, for a job without a GPU [default: [cluster] "
            "threads, else 1].",
        ),
        click.Option(
            ["--email"],
            help="Address for the e-mail when the job ends or fails "
            "[default: [cluster] email, else your login name at the site's "
            "mail domain].",
        ),
        click.Option(
            ["--dry-run"],
            is_flag=True,
            help="Print the job script(s); submit nothing.",
        ),
    ]


class SubmitCommand(ArgparseCompatCommand):
    """The pipeline's own parsing; ``--help`` lists the job options apart."""

    def format_options(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        """Write the job options, then the pipeline's."""
        pipeline_names = {param.name for param in _pipeline_params()}
        job: list[tuple[str, str]] = []
        shared: list[tuple[str, str]] = []
        for param in self.get_params(ctx):
            if (record := param.get_help_record(ctx)) is not None:
                (shared if param.name in pipeline_names else job).append(
                    record
                )
        for title, records in (
            ("Job options", job),
            ("Pipeline options", shared),
        ):
            with formatter.section(title):
                formatter.write_dl(records)


def build_command(environ: Mapping[str, str]) -> click.Command:
    """The ``submit`` command.

    Args:
        environ: Environment for ``sbatch``, which hands it to the job. It
            has to be the user's own, from before omero-screen filled in
            settings: those would reach the job as environment variables and
            override the config the job reads itself.
    """

    @click.pass_context
    def submit(ctx: click.Context, **params: Any) -> None:
        check_options(**params)
        _submit(ctx, environ)

    return SubmitCommand(
        name="submit",
        callback=submit,
        params=[*_job_options(), *_pipeline_params()],
        help=_HELP,
        context_settings=pipeline.context_settings,
        variadic_options=("--inference",),
        optional_value_options={"--track": TRACK_DEFAULT_MODEL},
    )


_HELP = """Run plates on a SLURM cluster, one job per plate.

Takes every option of `omero-screen` itself and passes it on. The settings
are checked first, as by `omero-screen doctor --offline`. Each job writes
its log, os<plate>.<job>.out, to the current folder.

SLURM defaults come from [cluster] in the site profile and your config.
"""


def _submit(ctx: click.Context, environ: Mapping[str, str]) -> None:
    """Check the settings, then print or submit a job per plate."""
    params = ctx.params
    dry_run: bool = params["dry_run"]
    if params["env"]:
        _use_env(params["env"])
    try:
        table = settings.load().section("cluster")
        cluster = Cluster.resolve(
            table,
            {
                key: params[key]
                for key in (
                    "partition",
                    "gpu",
                    "memory_gb",
                    "hours",
                    "threads",
                    "email",
                )
            },
        )
    except settings.ConfigError as err:
        raise click.ClickException(str(err)) from err
    if not table:
        click.echo(
            "Note: no [cluster] settings (site profile or user config); "
            "using the cluster's default partition unless --partition is "
            "given.",
            err=True,
        )
    if not _settings_ok(params) and not dry_run:
        raise click.ClickException("Not submitted: fix the above first.")

    # The environment this command runs from: the job keeps this release even
    # if an update changes `current` while it is queued.
    venv_bin = Path(sys.executable).parent
    if not (venv_bin / "omero-screen").is_file():
        raise click.ClickException(
            f"No omero-screen command in {venv_bin}; reinstall omero-screen."
        )
    options = pipeline_options(ctx)
    # A plate given twice must not run twice at the same time.
    plate_ids = list(dict.fromkeys(params["ids"]))
    scripts = {
        plate_id: job_script(plate_id, options, cluster, venv_bin)
        for plate_id in plate_ids
    }
    if dry_run:
        for script in scripts.values():
            click.echo(script)
        return
    if shutil.which("sbatch", path=environ.get("PATH")) is None:
        raise click.ClickException(
            "sbatch not found: submit from a login node of the cluster, or "
            "add --dry-run to see the job script."
        )
    for plate_id, script in scripts.items():
        result = subprocess.run(
            ["sbatch"],
            input=script,
            env=dict(environ),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise click.ClickException(
                f"sbatch refused plate {plate_id} (plates before it were "
                f"submitted):\n{(result.stderr or result.stdout).strip()}"
            )
        click.echo(f"Plate {plate_id}: {result.stdout.strip()}")


def _use_env(env: str) -> None:
    """Load ``.env.<env>``, as the job will; fail now if there is none."""
    from omero_screen import config

    roots = {config.find_project_root(), config.project_root}
    if not any((root / f".env.{env}").is_file() for root in roots):
        raise click.ClickException(
            f"--env {env}: no .env.{env} in "
            f"{' or '.join(str(root) for root in sorted(roots))}."
        )
    config.switch_env(env)


def _settings_ok(params: Mapping[str, Any]) -> bool:
    """Run doctor's offline checks; print problems, False if one is fatal."""
    from omero_screen import _apply_overrides, default_config, setup_cli

    if params["config"]:
        try:
            _apply_overrides(json.loads(Path(params["config"]).read_text()))
        except ValueError as err:
            raise click.ClickException(
                f"--config {params['config']}: {err}"
            ) from err
    if params["model"] or params["cp4"]:
        default_config.MODEL_OVERRIDE = params["model"] or "cp4:cpsam"
    problems = [c for c in setup_cli.submit_checks() if not c.ok]
    for check in problems:
        mark = "FAIL" if check.required else "WARN"
        click.echo(f"[{mark}] {check.name}: {check.detail}", err=True)
        click.echo(f"       fix: {check.fix}", err=True)
    return not any(check.required for check in problems)
