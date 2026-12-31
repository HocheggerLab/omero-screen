"""Deprecated alias of :mod:`omero_screen_track.track_view_model` (#75).

The Qt-free track-view model moved to the ``omero-screen-track`` package.
Importing this path still works for one release and returns the very same
module, so patching a name through either path has the same effect.
"""

import sys
import warnings

from omero_screen_track import track_view_model

warnings.warn(
    "omero_screen_napari.review.track_view_model moved to "
    "omero_screen_track.track_view_model; import from there. The alias will "
    "be removed in a later release.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = track_view_model
