"""Module for handling map annotations in OMERO.

This module provides functions for parsing, deleting, and adding map annotations to OMERO objects.

Available functions:

- parse_annotations(omero_object): Parse the key value pair annotations from any OMERO object.
- delete_map_annotations(conn, omero_object): Delete all map annotations from an OMERO object.
- delete_unnamespaced_map_annotations(conn, omero_object): Delete map annotations that carry no namespace.
- delete_map_annotation(conn, omero_object, key): Remove the map annotation from an OMERO object.
- add_map_annotations(conn, omero_object, map_annotations): Add map annotations to an OMERO object.

"""

from typing import Any

from loguru import logger
from omero.gateway import (
    BlitzGateway,
    BlitzObjectWrapper,
    MapAnnotationWrapper,
)


def _describe(omero_object: BlitzObjectWrapper) -> str:
    """Return a short ``Class:id`` label for log messages."""
    return f"{omero_object.OMERO_CLASS}:{omero_object.getId()}"


def parse_annotations(
    omero_object: BlitzObjectWrapper, ns: str | None = None
) -> dict[str, str]:
    """Parse the key value pair annotations from any OMERO object.

    Pass ``ns`` whenever the caller knows which namespace it means (for
    omero-screen metadata, ``OmeroScreenNS.METADATA``). Without it, the map
    annotations of every namespace -- including un-namespaced ones written by
    hand or by older versions -- are merged into one dict, and a key present
    in several of them takes whichever value is read last. Such an unscoped
    read logs a warning when keys from different namespaces collide with
    different values.

    Args:
        omero_object: Any OMERO object (Plate, Well, Image, etc.)
        ns: Namespace to filter annotations by. Recommended. If None, map
            annotations of all namespaces are merged (kept for backward
            compatibility).

    Returns:
        Dictionary of key-value pairs from map annotations
    """
    annotations = omero_object.listAnnotations(ns=ns)
    map_anns = [
        ann for ann in annotations if isinstance(ann, MapAnnotationWrapper)
    ]
    if ns is None:
        _warn_on_namespace_collisions(omero_object, map_anns)
    return {k: v for ann in map_anns for k, v in ann.getValue()}


def _warn_on_namespace_collisions(
    omero_object: BlitzObjectWrapper, map_anns: list[MapAnnotationWrapper]
) -> None:
    """Warn when an unscoped read merges conflicting keys across namespaces.

    Only keys present in more than one namespace with different values are
    reported; merging disjoint namespaces, or namespaces that agree, is silent.

    Args:
        omero_object: The object the annotations were read from.
        map_anns: The map annotations being merged.
    """
    values: dict[str, dict[str, set[str]]] = {}
    for ann in map_anns:
        namespace = ann.getNs() or "<none>"
        for key, value in ann.getValue():
            values.setdefault(key, {}).setdefault(namespace, set()).add(value)
    conflicts = sorted(
        key
        for key, by_ns in values.items()
        if len(by_ns) > 1 and len(set().union(*by_ns.values())) > 1
    )
    if conflicts:
        namespaces = sorted({ns for key in conflicts for ns in values[key]})
        logger.warning(
            f"parse_annotations({_describe(omero_object)}) without ns merged "
            f"conflicting values for {conflicts} from namespaces {namespaces}; "
            "pass ns= to read one namespace."
        )


def delete_map_annotations(
    conn: BlitzGateway, omero_object: BlitzObjectWrapper, ns: str | None = None
) -> None:
    """Delete all map annotations from an OMERO object.

    Args:
        conn: OMERO connection
        omero_object: Any OMERO object (Plate, Well, Image, etc.)
        ns: Optional namespace to filter annotations by. If None, all map annotations are deleted.

    """
    annotations = omero_object.listAnnotations(ns=ns)
    for ann in annotations:
        if isinstance(ann, MapAnnotationWrapper):
            conn.deleteObject(ann._obj)


def delete_unnamespaced_map_annotations(
    conn: BlitzGateway, omero_object: BlitzObjectWrapper
) -> int:
    """Delete the map annotations that carry no namespace from an OMERO object.

    Un-namespaced map annotations are left behind by versions of omero-screen
    that predate ``OmeroScreenNS.METADATA``, or are added by hand, and conflict
    with the namespaced metadata. Map annotations in any explicit namespace are
    kept.

    Args:
        conn: OMERO connection
        omero_object: Any OMERO object (Plate, Well, Image, etc.)

    Returns:
        The number of annotations deleted.
    """
    stale = [
        ann
        for ann in omero_object.listAnnotations()
        if isinstance(ann, MapAnnotationWrapper) and not ann.getNs()
    ]
    for ann in stale:
        conn.deleteObject(ann._obj)
    if stale:
        logger.info(
            f"Removed {len(stale)} un-namespaced map annotation(s) from "
            f"{_describe(omero_object)}"
        )
    return len(stale)


def delete_map_annotation(
    conn: BlitzGateway,
    omero_object: BlitzObjectWrapper,
    key: str,
    ns: str | None = None,
) -> None:
    """Remove the map annotation from an OMERO object.

    Args:
        conn: OMERO connection
        omero_object: Any OMERO object (Plate, Well, Image, etc.)
        key: Key to identify annotation
        ns: Optional namespace to filter annotations by. If None, all map annotations are searched.

    """
    # Get the existing map annotations of the image
    annotations = omero_object.listAnnotations(ns=ns)
    if map_anns := [
        ann for ann in annotations if isinstance(ann, MapAnnotationWrapper)
    ]:
        for ann in map_anns:
            if key in dict(ann.getValue()):
                conn.deleteObject(ann._obj)  # Delete the annotation


def add_map_annotations(
    conn: BlitzGateway,
    omero_object: BlitzObjectWrapper,
    map_annotations: dict[str, Any],
    ns: str | None = None,
) -> None:
    """Add map annotations to an OMERO object.

    Args:
        conn: OMERO connection
        omero_object: Any OMERO object (Plate, Well, Image, etc.)
        map_annotations: Dictionary of key-value pairs
        ns: Optional namespace.

    """
    key_value_data = [[str(k), str(v)] for k, v in map_annotations.items()]
    ann = MapAnnotationWrapper(conn)
    ann.setValue(key_value_data)
    if ns is not None:
        ann.setNs(ns)
    ann.save()
    omero_object.linkAnnotation(ann)
