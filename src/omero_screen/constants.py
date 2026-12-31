"""Module for constants used in OMERO.

This module provides namespace constants for annotations added to OMERO objects.
"""

from enum import StrEnum


class OmeroScreenNS(StrEnum):
    """Namespace constants for OMERO screen annotations."""

    METADATA = "omero-screen/metadata"
    DATASET = "omero-screen/dataset"
    PROVENANCE = "omero-screen/provenance"


#: Segmentation models by device when none are configured: Cellpose 4 on an
#: NVIDIA GPU, stock Cellpose 3 elsewhere.
CP4_DEFAULT = "cp4:cpsam"
CP3_DEFAULTS = {"nuclei": "cp3:nuclei", "cell": "cp3:cyto3"}
