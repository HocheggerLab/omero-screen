"""The beta rewrite of a develop checkout for the docs build."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "docs_beta",
    Path(__file__).resolve().parents[3] / "scripts" / "docs_beta.py",
)
assert _spec and _spec.loader
docs_beta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(docs_beta)

SITE = "https://hocheggerlab.github.io/omero-screen/"


def test_sites_move_under_beta_with_a_banner(tmp_path: Path) -> None:
    (tmp_path / "great-docs.yml").write_text(f"module: x\nsite_url: {SITE}\n")
    sub = tmp_path / "packages" / "cellview"
    sub.mkdir(parents=True)
    (sub / "great-docs.yml").write_text(
        f"site_url: {SITE}cellview/\nannouncement:\n"
        f'  content: "[home]({SITE})"\n  type: info\n'
    )
    docs_beta.main(tmp_path)
    root = (tmp_path / "great-docs.yml").read_text()
    assert f"site_url: {SITE}beta/" in root
    assert "Beta documentation" in root
    cellview = (sub / "great-docs.yml").read_text()
    assert f"{SITE}beta/cellview/" in cellview
    assert f"[home]({SITE}beta/)" in cellview  # its own text, now beta
    assert f"[Stable documentation]({SITE})" in cellview


def test_install_commands_take_the_beta_channel_from_develop() -> None:
    base = "https://raw.githubusercontent.com/HocheggerLab/omero-screen/"
    one_line = f"curl -LsSf {base}main/install.sh | sh -s -- --local-server"
    wrapped = f"curl -LsSf {base}main/install.sh \\\n  | sh"
    assert docs_beta.beta_install_commands(one_line) == (
        f"curl -LsSf {base}develop/install.sh | OMERO_SCREEN_CHANNEL=beta sh "
        "-s -- --local-server"
    )
    assert docs_beta.beta_install_commands(wrapped).endswith(
        "| OMERO_SCREEN_CHANNEL=beta sh"
    )
    branch = f"curl {base}$BRANCH/install.sh | sh"
    assert docs_beta.beta_install_commands(branch) == branch


def test_built_sites_are_left_alone(tmp_path: Path) -> None:
    built = tmp_path / "_site" / "x.md"
    built.parent.mkdir()
    built.write_text(
        "https://raw.githubusercontent.com/HocheggerLab/omero-screen/main/install.sh | sh"
    )
    docs_beta.main(tmp_path)
    assert "main/install.sh" in built.read_text()
