"""Flatfield correction masks for a run.

:func:`flatfieldcorr` loads the run's stored correction, or computes one per
channel from a sample of the run's fields and stores it together with a
check figure per channel. Reading fields and storing results go through the
run's :class:`~omero_screen.backends.base.Source` and
:class:`~omero_screen.backends.base.Store`; nothing here talks to OMERO.
"""

import random
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from loguru import logger
from matplotlib.figure import Figure
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn

from omero_screen.aggregator import ImageAggregator
from omero_screen.backends.base import FieldInfo, Source, Store
from omero_screen.general_functions import scale_img

matplotlib.use(
    "Agg"
)  # non-interactive backend — prevents display windows accumulating during pipeline runs


def flatfieldcorr(
    source: Source, store: Store, channel_data: dict[str, str]
) -> dict[str, npt.NDArray[Any]]:
    """The run's flatfield correction masks, computed and stored if missing.

    Args:
        source: The run's images.
        store: Where the correction is stored.
        channel_data: Channel name -> channel index.

    Returns:
        Channel name -> correction mask.
    """
    image_dict = store.load_flatfield()
    if image_dict is None:
        image_dict, figures = generate_corr_dict(source, channel_data)
        store.save_flatfield(image_dict, figures)
        for fig in figures.values():
            plt.close(fig)
    if len(image_dict) == 0:
        raise ValueError("No flatfield correction masks found")
    logger.info("Flatfield correction masks successfully loaded")
    return image_dict


def flatfieldcorr_name(plate_id: int) -> str:
    """Get the name of the plate flatfield correction image.

    Args:
        plate_id: Plate ID

    Returns:
        Image name.
    """
    return f"{plate_id}_flatfield_masks"


def generate_corr_dict(
    source: Source, channels: dict[str, str]
) -> tuple[dict[str, npt.NDArray[Any]], dict[str, Figure]]:
    """Compute a flatfield correction mask and a check figure per channel.

    Args:
        source: The run's images.
        channels: Channel name -> channel index.

    Returns:
        Channel name -> mask (ordered by channel index), and channel name ->
        check figure.
    """
    logger.info(
        f"Assembling Flatfield Correction Masks for {len(channels):d} Channels"
    )
    corr_dict = {}
    figures = {}
    fields = random_fields(source)
    for ch, idx in channels.items():
        norm_mask = aggregate_imgs(source, fields, int(idx))
        example = gen_example(source, fields, int(idx), norm_mask)
        figures[ch] = example_fig(example, ch)
        corr_dict[ch] = (
            norm_mask  # associates channel name with flatfield mask
        )
    ordered = {
        k: corr_dict[k]
        for k, v in sorted(channels.items(), key=lambda item: item[1])
    }
    return ordered, figures


#: Below this many fields the flatfield estimate is unreliable (a WARNING).
MIN_FLATFIELD_FIELDS = 10


def random_fields(source: Source) -> list[FieldInfo]:
    """Every field of the run, or a random 100 if there are more.

    A run with fewer than :data:`MIN_FLATFIELD_FIELDS` fields (a small
    dataset) gets a WARNING: the correction then follows the cells in those
    few images rather than the illumination.

    Args:
        source: The run's images.

    Returns:
        The fields to sample the correction from.
    """
    fields = [f for unit in source.units() for f in unit.fields]
    if len(fields) < MIN_FLATFIELD_FIELDS:
        logger.warning(
            f"Only {len(fields):d} images to estimate the flatfield "
            f"correction from (fewer than {MIN_FLATFIELD_FIELDS:d}); it may "
            "be unreliable."
        )
    return fields if len(fields) <= 100 else random.sample(fields, 100)


def aggregate_imgs(
    source: Source, fields: list[FieldInfo], channel: int
) -> npt.NDArray[Any]:
    """Aggregate a channel over the fields into a normalised correction mask.

    Up to 10 random timepoints are taken per field; a Z-stack contributes its
    maximum projection.

    Args:
        source: The run's images.
        fields: Fields to aggregate.
        channel: Channel index.

    Returns:
        Flatfield correction mask for the given channel.
    """
    agg = ImageAggregator(60)
    with Progress(
        TextColumn("[cyan]Flatfield correction[/]  ch {task.description}"),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
    ) as progress:
        task = progress.add_task(str(channel), total=len(fields))
        for field in fields:
            # Validate channel index against actual image channels
            if channel >= field.size_c:
                raise IndexError(
                    f"Channel index {channel} is out of range for image {field.image_id} "
                    f"which has {field.size_c} channels (valid indices: 0-{field.size_c - 1}). "
                    f"Check your channel metadata — the channel indices in the Excel file "
                    f"must match the actual channels in your images."
                )
            # Get random timepoints
            num_images_to_select = min(10, field.size_t)
            selected_t = random.sample(
                range(field.size_t), num_images_to_select
            )
            for t in selected_t:
                image_array = source.read_field(field, t=t, c=channel)
                if field.size_z > 1:
                    image_array = np.max(image_array, axis=1, keepdims=True)
                # images should be 2D so remove TZC
                agg.add_image(image_array.squeeze(axis=(0, 1, 4)))
            progress.update(task, advance=1)
    blurred_agg_img = agg.get_gaussian_image(30)
    assert blurred_agg_img is not None, "Failed to aggregated image"
    norm_img: npt.NDArray[Any] = blurred_agg_img / blurred_agg_img.mean()
    return norm_img


def random_timgs(image_array: npt.NDArray[Any]) -> list[npt.NDArray[Any]]:
    """Selects up to 10 random timepoint images from a 5D image array.

    Args:
        image_array: A numpy array of images, where the first dimension
            represents timepoints.

    Returns:
        A list of numpy arrays, each corresponding to a selected timepoint.
    """
    individual_images: list[npt.NDArray[Any]] = []
    num_images_to_select = min(
        10, image_array.shape[0]
    )  # Ensure we don't select more than available
    selected_indices = random.sample(
        range(image_array.shape[0]), num_images_to_select
    )
    individual_images.extend(
        image_array[index : index + 1] for index in selected_indices
    )
    return individual_images


def gen_example(
    source: Source,
    fields: list[FieldInfo],
    channel: int,
    mask: npt.NDArray[Any],
) -> list[tuple[npt.NDArray[Any], str]]:
    """Generates an example image that applies the flatfield correction mask.

    Args:
        source: The run's images.
        fields: Fields to pick the example from.
        channel: Channel index.
        mask: Flatfield correction mask to apply to the image.

    Returns:
        List of tuples, each containing an image or image data and a title for that image or data.
    """
    field = random.choice(fields)
    # The first plane: z = 0, t = 0.
    example_img = source.read_field(field, t=0, c=channel)[0, 0, :, :, 0]
    scaled = scale_img(example_img)
    corr_img = example_img / mask
    bgcorr_img = corr_img - np.percentile(corr_img, 0.2) + 1
    corr_scaled = scale_img(bgcorr_img)
    # order all images for plotting
    return [
        (scaled, "original image"),
        (np.diagonal(example_img), "diag. intensities"),
        (corr_scaled, "corrected image"),
        (np.diagonal(corr_img), "diag. intensities"),
        (mask, "flatfield correction mask"),
    ]


def example_fig(
    data_list: list[tuple[npt.NDArray[Any], str]], channel: str
) -> Figure:
    """The check figure of one channel's correction.

    Args:
        data_list: List of tuples, each containing an image or image data and a title for that image or data.
        channel: Channel name (the figure is stored as
            ``<channel>_flatfield_check.pdf``).

    Returns:
        The figure; the caller stores and closes it.
    """
    fig, ax = plt.subplots(1, 5, figsize=(20, 5))
    for i, data_tuple in enumerate(data_list):
        plt.sca(ax[i])
        if i in [0, 2, 4]:
            plt.imshow(data_tuple[0], cmap="gray")
        else:
            plt.plot(data_tuple[0])
            # TODO: what is this for?
            plt.ylim(0, 10 * data_tuple[0].min())
        plt.title(data_tuple[1])
    fig.tight_layout()
    return fig
