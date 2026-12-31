# OMERO-Screen

High-content IF microscopy monorepo: OMERO → Cellpose segmentation → feature extraction → cell-cycle analysis → DuckDB (CellView) → publication figures. `uv` workspace, Python 3.12–3.14 (3.14 default), six packages.

GitHub: https://github.com/Helfrid/omero-screen · Docs: https://hocheggerlab.github.io/omero-screen/

## Memory lives in the Obsidian vault

Architecture and design detail are **not** in this file — they live in the vault (`/Users/hh65/Notes`), pulled on demand via the **obsidian-vault-manager** skill. A copy here only goes stale.

**Session start:** load the obsidian-vault-manager skill → run the MOC scan → anchor to [[@OmeroScreen]] and read [[@OmeroScreen_progresslog]] → read the in-scope package sub-MOC (table below), pulling linked notes via layered retrieval only as needed. Create a missing MOC/log before proceeding (MOCs use What/Why/How/When; no Bases embed unless asked).

**Logging (append-only, Did / Decided / Next):** satellite-package work → its `&Package_progresslog`; main-pipeline (core) and global / cross-package changes → [[@OmeroScreen_progresslog]]. Log decisions, commits, results, and session end; update the active MOC's `next_task` when it changes.

### Package → vault map

| Package | Path | Sub-MOC | Log to |
|---|---|---|---|
| omero-screen (core / main pipeline) | `src/omero_screen/` | [[&OmeroScreenCore]] | [[@OmeroScreen_progresslog]] |
| omero-utils | `packages/omero-utils/` | [[&OmeroUtils]] | [[&OmeroUtils_progresslog]] |
| cellview | `packages/cellview/` | [[&Cellview]] | [[&Cellview_progresslog]] |
| omero-screen-plots | `packages/omero-screen-plots/` | [[&OmeroScreenPlots]] | [[&OmeroScreenPlots_progresslog]] |
| omero-screen-napari | `packages/omero-screen-napari/` | [[&OmeroScreenNapari]] | [[&OmeroScreenNapari_progresslog]] |
| cellclass | `packages/cellclass/` | [[&CellClass]] | [[&CellClass_progresslog]] |

Live-cell tracking: [[&OmeroScreenTracking]].

## Operational quick reference

- **Tooling:** `uv` only, never pip — `uv sync --dev`, `uv run <cmd>`. `ruff check . && ruff format .` · `uv run ty check` (type checker, pinned; `# ty: ignore[rule]`, not mypy ignores) · `pytest`. Conventional commits via `cz commit`; don't bypass pre-commit hooks.
- **Run:** `omero-screen <plate_id> [--env production] [--segmentation] [--inference model.pth] [--stitch] [--stream-stitch] [--track [model]]` · `cellview projects|project|experiment|plate|import {csv,plate,screen}|export|delete|explore` · `cellclass {dataset,sample,train,test,batch,sbatch,extract}` · `omero-train {list,stats,migrate,export,delete}` · `pytest tests/unit_tests/<package>` · `omero-integration-test e2e_connection`.
- **CLIs are Click, not argparse** (since 2026-08-28). All four public commands — `omero-screen`, `cellview`, `cellclass`, `omero-train` — are Click groups. Two consequences: abbreviated long options no longer work (`--seg` must be `--segmentation`; argparse allowed unambiguous prefixes, Click does not), and the CLI reference in the docs is generated from the command objects, so never hand-write option tables. `bin/*.py` utilities are internal and remain on argparse.
- **Stitch calibration is per objective** (since 2026-09-30). Tiles are placed by grid arithmetic (stage positions give the grid index, not the spacing), so `overlap_*`/`translate_*` must match the acquisition — and they scale with magnification. `STITCH_CALIBRATIONS` in `omero_utils.stitching` is keyed by pixel size: 10x (1.2 µm) → 7/7/-3/3, 20x (0.6 µm) → 25/26/-5/4. Selected automatically from `MetadataParser.pixel_size` and logged at INFO; an unknown pixel size falls back to the 10x values with a warning. `OMERO_SCREEN_STITCH_CONFIG` overrides the table and disables selection. Check any stitched plate with `uv run python scripts/diagnose_stitch_seams.py <plate_id>` — a duplication peak at *d* px means `overlap` is short by *d*.
- **Stitched-well host RAM:** flatfield-corrected fields are float32 (not float64) — halves the canvas. Streaming the stitch one timepoint at a time (peak ≈ canvas + one frame's fields vs all fields + canvas, at the cost of `n_fields × T` OMERO reads) is **auto-enabled** when the estimated peak exceeds the host-RAM budget (cgroup/SLURM limit). Force with `--stream-stitch` / `--no-stream-stitch` (`OMERO_SCREEN_STITCH_STREAMING=1|0`). Requires `--stitch`. (Feature extraction still holds the full canvas — see [[&OmeroScreenTracking]] for the remaining Peak-B work.)
- **Tracking (Trackastra):** `--track [model]` (default `general_2d`) relabels nuclei with a stable `track_id` across T; requires `--stitch` and a timelapse (T>1), no-op on single-timepoint. Adds `track_id`/`parent_track_id` (+`_raw`) to measurements → CellView. `--track-mode greedy|greedy_nodiv|ilp`. **Memory is auto-managed** — Trackastra's attention is a dense `(heads, N, N)` matrix (`N ≈ window × detections_per_frame`, O(N²)), so by default tracking stays on the GPU and **auto-reduces the temporal window** to fit free VRAM (calibrated estimate, logged). Overrides: `--track-window N` (force a window); `--track-device cpu` (run the identical computation in host RAM — slower, no VRAM ceiling, full window — the accuracy-first option); `--track-batch-size N` (default 4, only matters with many windows). A diagnostic log line reports frames / objects-per-frame / effective window / detections-per-window. **`--track-correct`** (needs `--track`) corrects the first pass before measuring — fragments merged, debris hidden, second Trackastra pass, geminin-gated divisions on PIP-FUCCI plates (`omero_screen.track_correction`); masks in OMERO stay the first pass, the table goes to the well as `track_correction.csv` / `track_lineage.csv` / `track_events.csv`, and the zarr-cache build copies it beside the cache.
- **Release channels (#125):** stable = `main`, auto-tagged `omero-screen-vX.Y.Z`; beta = `develop`, tagged `vX.Y.ZbN` by the manual *Beta release* workflow. New features target `develop`; the published pipeline is `main`. `install.sh --beta` / `self update --channel beta|stable`; the install remembers its channel (`INSTALLED_CHANNEL`).
- **Test server:** parallel OMERO at 127.0.0.2:4064 (root/omero), web http://127.0.0.2:4080 — `./scripts/manage_test_server.sh start|stop|status|restart`. Three separate compose projects, each with its own volumes: `omero-screen` (dev, `docker-compose.yml`), `omero-screen-local` (`omero-screen server`), `omero-screen-test` (this one). The dev server publishes on all interfaces by default, which blocks 127.0.0.2; to run both, start it with `OMERO_DEV_BIND=127.0.0.1`. macOS needs `sudo ifconfig lo0 alias 127.0.0.2` once per boot.
- **Env:** `.env.{development,production,e2etest}` via `ENV` (default development). Required: OMERO `USERNAME`/`PASSWORD`/`HOST`, CellView `DATABASE_PATH`/`TEST_DATABASE`. Optional: `OMERO_SCREEN_CONFIG`, `OMERO_SCREEN_STITCH_CONFIG`, `OMERO_SCREEN_INFERENCE_MODEL`, `OMERO_SCREEN_CLEAR_BORDER`, `OMERO_SCREEN_TRACKING_MODEL`, `OMERO_SCREEN_TRACKING_MODE`, `OMERO_SCREEN_TRACKING_BATCH_SIZE`, `OMERO_SCREEN_TRACKING_DEVICE`, `OMERO_SCREEN_TRACKING_WINDOW`, `OMERO_SCREEN_TRACK_CORRECTION`, `OMERO_SCREEN_STITCH_STREAMING`.
- **Workspace members:** `.`, `packages/{omero-utils,omero-screen-napari,omero-screen-plots,cellview,cellclass,omero-screen-track}`. `omero-screen-track` holds the GUI-free tracking logic (repair, edit log, fates/phases, review queue, correction); Trackastra itself and the stitched-well steps stay in core (#75).
