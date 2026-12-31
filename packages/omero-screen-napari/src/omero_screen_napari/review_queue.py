"""Deprecated alias of :mod:`omero_screen_track.queue_file` (#75).

The queue, decisions and drafts files moved to the ``omero-screen-track``
package. Importing this path still works for one release and returns the very
same module, so patching a name through either path has the same effect.
"""

import sys
import warnings

from omero_screen_track import queue_file

warnings.warn(
    "omero_screen_napari.review_queue moved to omero_screen_track.queue_file; "
    "import from there. The alias will be removed in a later release.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = queue_file
