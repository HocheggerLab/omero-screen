"""``omero-screen submit``: job scripts, SLURM defaults, submission.

``sbatch`` is a stub that records its stdin and environment; nothing reaches
a cluster or an OMERO server.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner, Result

import bin.run_omero_screen as pipeline_module
from bin.submit_omero_screen import build_command
from omero_screen import default_config, settings

SBATCH = """#!/bin/sh
[ -f "$FAKE/refuse" ] && { echo "invalid partition" >&2; exit 1; }
n=$(ls "$FAKE" | grep -c job)
cat > "$FAKE/job$n"
env > "$FAKE/env$n"
echo "Submitted batch job 10$n"
"""


@pytest.fixture(autouse=True)
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A configured user on a machine with a stub sbatch; its folder."""
    fake = tmp_path / "fake"
    fake.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(SBATCH)
    (bin_dir / "sbatch").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(fake))
    # A name that never resolves: nothing here may connect.
    monkeypatch.setenv("HOST", "omero.invalid")
    monkeypatch.setenv("USERNAME", "ab123")
    monkeypatch.setenv("PASSWORD", "s3cret")
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
    monkeypatch.setattr(default_config, "MODEL_OVERRIDE", None)
    monkeypatch.setattr(default_config, "MODEL_DICT", {})
    monkeypatch.setattr("getpass.getuser", lambda: "me")
    settings.write_user_config({"site": "sussex"})
    monkeypatch.chdir(tmp_path)
    return fake


def _submit(*args: str, environ: dict[str, str] | None = None) -> Result:
    command = build_command(environ or dict(os.environ))
    return CliRunner().invoke(command, list(args))


def _script(*args: str) -> str:
    result = _submit(*args, "--dry-run")
    assert result.exit_code == 0, result.output
    syntax = subprocess.run(
        ["bash", "-n"], input=result.stdout, text=True, capture_output=True
    )
    assert syntax.returncode == 0, syntax.stderr
    return result.stdout


def _directives(script: str) -> list[str]:
    return [
        shlex.split(line)[1]
        for line in script.splitlines()
        if line.startswith("#SBATCH")
    ]


def _pipeline_call(script: str) -> list[str]:
    """The arguments the job gives omero-screen."""
    command = str(Path(sys.executable).parent / "omero-screen")
    (line,) = (
        line
        for line in script.splitlines()
        if line.startswith(shlex.quote(command))
    )
    return shlex.split(line)[1:]


def test_sussex_requests_what_omero_screen_sbatch_does() -> None:
    assert _directives(_script("123")) == [
        "--job-name=os123",
        "--output=os123.%j.out",
        "--partition=gpu",
        "--mail-user=me@sussex.ac.uk",
        "--mail-type=END,FAIL",
        "--mem=32G",
        "--time=24:00:00",
        "--gres=gpu",
    ]


def test_user_config_and_options_override_the_site() -> None:
    settings.write_user_config(
        {
            "site": "sussex",
            "cluster": {
                "hours": 48,
                "memory_gb": 64,
                "email": "me@lab.org",
                "sbatch_options": ["--account=lab one"],
            },
        }
    )
    script = _script("123", "--memory", "128", "--no-gpu", "-t", "4")
    got = _directives(script)
    assert {
        "--time=48:00:00",
        "--mem=128G",
        "--mail-user=me@lab.org",
        "--ntasks=4",
        "--account=lab one",
    } <= set(got)
    assert not any(d.startswith("--gres") for d in got)
    assert "torch" not in script


def test_without_a_cluster_table_slurm_decides() -> None:
    settings.write_user_config({"omero": {"username": "ab123"}})
    got = _directives(_script("123"))
    assert not any(d.startswith(("--partition", "--mail")) for d in got)


@pytest.mark.parametrize("value", ["two days", True])
def test_a_wrong_type_in_the_config_is_an_error(value: object) -> None:
    settings.write_user_config({"cluster": {"hours": value}})
    result = _submit("123", "--dry-run")
    assert result.exit_code == 1
    assert "[cluster] hours" in result.output


def test_every_pipeline_option_reaches_the_pipeline(tmp_path: Path) -> None:
    """Parsing the job's command gives what the user's command would have."""
    (tmp_path / "my config.json").write_text("{}")
    values = {
        "config": "my config.json",
        "stitch_config": "my config.json",
        "track_mode": "ilp",
        "track_device": "cpu",
    }
    args = ["123"]
    for param in pipeline_module.cli.params:
        # switch_env needs a .env file: tested on its own below.
        if not param.expose_value or param.name in ("ids", "env"):
            continue
        flag = max(param.opts, key=len)
        if param.name == "stream_stitch":
            args.append("--no-stream-stitch")
        elif param.is_flag:
            args.append(flag)
        elif param.multiple:
            args += [flag, "a b", "$(c)"]
        else:
            args += [flag, values.get(param.name, "7")]

    def parsed(argv: list[str]) -> dict[str, object]:
        with (
            patch.object(pipeline_module, "_apply_environment") as env,
            patch.object(pipeline_module, "_run") as run,
        ):
            result = CliRunner().invoke(pipeline_module.cli, argv)
        assert result.exit_code == 0, result.output
        return env.call_args.kwargs | run.call_args.kwargs

    direct = parsed(args)
    for key in ("config", "stitch_config"):
        direct[key] = str(tmp_path / "my config.json")
    assert parsed(_pipeline_call(_script(*args))) == direct


def test_defaults_are_left_to_the_pipeline() -> None:
    assert _pipeline_call(_script("123")) == ["123"]


def test_values_are_not_run_by_the_shell(tmp_path: Path) -> None:
    script = _script("123", "--inference", "x; touch pwned", "--no-gpu")
    # Run the script with a harmless command in place of omero-screen.
    command = shlex.quote(str(Path(sys.executable).parent / "omero-screen"))
    script = script.replace(command, "true").replace("bash -l", "bash")
    subprocess.run(["bash"], input=script, text=True, check=True)
    assert not (tmp_path / "pwned").exists()


def test_a_line_break_cannot_add_a_directive() -> None:
    result = _submit("1", "--dry-run", "--partition", "gpu\n#SBATCH -p big")
    assert result.exit_code == 1
    assert "Line break" in result.output


def test_one_job_per_plate_with_the_users_own_environment(
    cluster: Path,
) -> None:
    # As in main(): the environment from before settings filled it in.
    environ = {k: v for k, v in os.environ.items() if k != "HOST"}
    result = _submit("123", "124", "123", environ=environ)
    assert result.exit_code == 0, result.output
    assert "Plate 124: Submitted batch job 101" in result.output
    jobs = sorted(p.name for p in cluster.glob("job*"))
    assert jobs == ["job0", "job1"]
    assert "--job-name=os123" in (cluster / "job0").read_text()
    assert "HOST=omero.invalid" not in (cluster / "env0").read_text()


def test_nothing_is_submitted_without_a_login(
    cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PASSWORD")
    result = _submit("123")
    assert result.exit_code == 1
    assert "omero-screen setup" in result.output
    assert not list(cluster.glob("job*"))


def test_a_refused_job_is_an_error(cluster: Path) -> None:
    (cluster / "refuse").touch()
    result = _submit("123")
    assert result.exit_code == 1
    assert "invalid partition" in result.output


def test_a_machine_without_sbatch_is_an_error() -> None:
    result = _submit("123", environ={"PATH": "/nonexistent"})
    assert result.exit_code == 1
    assert "--dry-run" in result.output


def test_options_the_pipeline_refuses_are_refused_here() -> None:
    assert _submit("123", "--track-correct").exit_code == 2
    assert _submit("123", "--config", "missing.json").exit_code == 2
    result = _submit("123", "--env", "no-such-env")
    assert result.exit_code == 1 and ".env.no-such-env" in result.output


def test_main_dispatches_submit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["omero-screen", "submit", "--help"])
    with pytest.raises(SystemExit) as stop:
        pipeline_module.main()
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "Job options" in out and "Pipeline options" in out
