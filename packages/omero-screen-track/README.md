# omero-screen-track

GUI-free cell-tracking logic for the OMERO-Screen platform: lineage repair on
PIP-FUCCI timelapse plates, the Track Review edit log and its replay, debris,
cell fates and phases, the review queue and its files, and the track-view
model. The napari Track Review widget and the `cellview` track commands are
front ends to it.

## Status

Version: ![version](https://img.shields.io/badge/version-0.11.0-blue)

[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)

Part of the [omero-screen](https://github.com/HocheggerLab/omero-screen) monorepo.
Moved out of `cellview.tracks` and napari's `review` (#75); the old paths remain
as aliases for one release.
