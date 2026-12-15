"""Segmentation and region properties of images using scikit-image and PyTorch."""

import logging

import numpy as np
import torch
from skimage.measure import label

# Use the same logger as the tracker so that debug messages from regionprops
# functions end up in the tracking log file
logger = logging.getLogger("image_processing.tracker")


# Make sure that log messages always have an index
def default_index_filter(record: logging.LogRecord):
    record.index = record.index if hasattr(record, "index") else -1
    return record


logger.addFilter(default_index_filter)


def find_objects(
    labels: torch.Tensor, frame_idx: int = -1
) -> list[tuple[slice, slice]]:
    """Return each object's bounding-box slices in a labeled image.

    frame_idx is only used for logging.
    """
    logger.debug("Start: Finding objects in labeled image", extra={'index': frame_idx})
    coordinates = torch.nonzero(labels, as_tuple=False)
    if coordinates.numel() == 0:
        logger.debug("End: Finding objects in labeled image", extra={'index': frame_idx})
        return []

    _, component_indices = torch.unique(
        labels[coordinates[:, 0], coordinates[:, 1]],
        sorted=True,
        return_inverse=True,
    )
    component_count = int(component_indices.max().item()) + 1
    row_min = torch.full(
        (component_count,), labels.shape[0], dtype=torch.long, device=labels.device
    )
    row_max = torch.full(
        (component_count,), -1, dtype=torch.long, device=labels.device
    )
    col_min = torch.full(
        (component_count,), labels.shape[1], dtype=torch.long, device=labels.device
    )
    col_max = torch.full(
        (component_count,), -1, dtype=torch.long, device=labels.device
    )
    row_min.scatter_reduce_(0, component_indices, coordinates[:, 0], reduce="amin")
    row_max.scatter_reduce_(0, component_indices, coordinates[:, 0], reduce="amax")
    col_min.scatter_reduce_(0, component_indices, coordinates[:, 1], reduce="amin")
    col_max.scatter_reduce_(0, component_indices, coordinates[:, 1], reduce="amax")
    bounds = torch.stack((row_min, row_max, col_min, col_max), dim=1).cpu().tolist()
    objects = [
        (slice(r_min, r_max + 1), slice(c_min, c_max + 1))
        for r_min, r_max, c_min, c_max in bounds
    ]
    logger.debug("End: Finding objects in labeled image", extra={'index': frame_idx})
    return objects


def determine_labels(
    buffer: torch.Tensor,
    min_area_pixels: float,
    max_area_pixels: float,
    frame_idx: int = -1,
) -> torch.Tensor:
    """Label 4-connected components on the CPU and return labels on the input device.

    frame_idx is only used for logging.
    """
    logger.debug("Start: Determining labels", extra={'index': frame_idx})
    binary_image = (buffer.max() - buffer) > 0
    labels = torch.as_tensor(
        label(binary_image.cpu().numpy(), connectivity=1),
        device=buffer.device,
        dtype=torch.int64,
    )
    component_sizes = torch.bincount(labels.ravel())
    wrong_size = (component_sizes < min_area_pixels) | (
        component_sizes > max_area_pixels
    )    
    labels[wrong_size[labels]] = 0
    logger.debug("End: Determining labels", extra={'index': frame_idx})
    return labels


def determine_images(
    labels: torch.Tensor,
    frame_idx: int = -1,
) -> tuple[list[torch.Tensor], list[tuple[slice, slice]], list[tuple[torch.Tensor, ...]]]:
    """Return per-object images, bounding-box slices and nonzero indices.

    frame_idx is only used for logging.
    """
    logger.debug("Start: Determining images for labeled image", extra={'index': frame_idx})
    objects = find_objects(labels, frame_idx)
    images = [labels[sl] != 0 for sl in objects]
    indices_all = [torch.nonzero(image, as_tuple=True) for image in images]
    logger.debug("End: Determining images for labeled image", extra={'index': frame_idx})
    return images, objects, indices_all


def calculate_axis_properties(
    covariance_xx: torch.Tensor,
    covariance_yy: torch.Tensor,
    covariance_xy: torch.Tensor,
    frame_idx: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return axis lengths and CCW major-axis angle from Cartesian x/y covariance.

    frame_idx is only used for logging.
    """
    half_trace = (covariance_xx + covariance_yy) * 0.5
    radius = torch.sqrt(
        ((covariance_xx - covariance_yy) * 0.5).square() + covariance_xy.square()
    )
    minor_axis_length = 4 * (half_trace - radius).clamp_min(0).sqrt()
    major_axis_length = 4 * (half_trace + radius).clamp_min(0).sqrt()
    # Preserve the historical tracker convention for equal moments, including
    # the arbitrary angle of isotropic shapes.
    orientation = torch.where(
        covariance_xx == covariance_yy,
        torch.where(covariance_xy < 0, -torch.pi / 4, torch.pi / 4),
        torch.atan2(2 * covariance_xy, covariance_xx - covariance_yy) / 2,
    )
    return major_axis_length, minor_axis_length, orientation


def determine_properties(
    labels: torch.Tensor,
    start_frame_idx: int,
    regionprops: tuple[str, ...] = ("bbox", "ellipse"),
) -> dict[str, torch.Tensor]:
    """Calculate region properties for objects in a labeled image."""
    logger.debug(
        f"Start: Determining properties for frame {start_frame_idx}",
        extra={'index': start_frame_idx},
    )
    images, objects, indices_all = determine_images(labels, start_frame_idx)
    properties = extract_properties(
        start_frame_idx, images, objects, indices_all, regionprops
    )
    logger.debug(
        f"End: Determining properties for frame {start_frame_idx}",
        extra={'index': start_frame_idx},
    )
    return properties


def extract_properties(
    start_frame_idx: int,
    images: list[torch.Tensor],
    objects: list[tuple[slice, slice]],
    indices_all: list[tuple[torch.Tensor, ...]],
    regionprops: tuple[str, ...] = ("bbox", "ellipse", "orientation"),
    nnet_features=None,
) -> dict[str, torch.Tensor]:
    logger.debug(
        f"Start: Extracting properties for frame {start_frame_idx}",
        extra={'index': start_frame_idx},
    )
    if nnet_features is None:
        nnet_features = {}
    if "orientation" in regionprops and "ellipse" not in regionprops:
        raise ValueError(
            "The 'orientation' property can only be calculated if 'ellipse' is requested."
        )

    device = images[0].device if images else torch.device("cpu")
    float_dtype = torch.float32
    int_dtype = torch.int64
    if not images:
        logger.debug(
            f"End: Extracting properties for frame {start_frame_idx}",
            extra={'index': start_frame_idx},
        )
        results = {
            "frame": torch.empty(0, dtype=int_dtype, device=device),
            "centroid-0": torch.empty(0, dtype=float_dtype, device=device),
            "centroid-1": torch.empty(0, dtype=float_dtype, device=device),
        }
        if "bbox" in regionprops:
            for key in ("bbox-0", "bbox-1", "bbox-2", "bbox-3"):
                results[key] = torch.empty(0, dtype=int_dtype, device=device)
        if "ellipse" in regionprops:
            results["minor_axis_length"] = torch.empty(
                0, dtype=float_dtype, device=device
            )
            results["major_axis_length"] = torch.empty(
                0, dtype=float_dtype, device=device
            )
            if "orientation" in regionprops:
                results["orientation"] = torch.empty(
                    0, dtype=float_dtype, device=device
                )
        return results

    centroid = []
    minor_axis_length = []
    major_axis_length = []
    orientations = []
    if "ellipse" in regionprops:
        for image, sl in zip(images, objects):
            coordinates = torch.nonzero(image, as_tuple=False).to(float_dtype)
            center = coordinates.mean(dim=0)
            centroid.append(
                center
                + center.new_tensor([sl[0].start, sl[1].start])
            )

            centered = coordinates - center
            mass = coordinates.shape[0]
            mu20 = centered[:, 0].square().sum() / mass
            mu02 = centered[:, 1].square().sum() / mass
            mu11 = (centered[:, 0] * centered[:, 1]).sum() / mass
            # Rows increase downwards, so negate row/column covariance for Cartesian y.
            major_length, minor_length, orientation = calculate_axis_properties(
                mu02, mu20, -mu11, frame_idx=start_frame_idx
            )
            major_axis_length.append(major_length)
            minor_axis_length.append(minor_length)
            if "orientation" in regionprops:
                orientations.append(orientation)
    else:
        centroid = [
            torch.stack(
                (
                    indices[0].to(float_dtype) + sl[0].start,
                    indices[1].to(float_dtype) + sl[1].start,
                )
            ).mean(dim=1)
            for indices, sl in zip(indices_all, objects)
        ]

    properties = {
        "frame": torch.full(
            (len(objects),), start_frame_idx, dtype=int_dtype, device=device
        ),
        "centroid-0": torch.stack(centroid)[:, 0],
        "centroid-1": torch.stack(centroid)[:, 1],
    }

    if "bbox" in regionprops:
        bboxes = torch.tensor(
            [
                [sl[0].start, sl[1].start, sl[0].stop, sl[1].stop]
                for sl in objects
            ],
            dtype=torch.int32,
            device=device,
        )
        for index in range(4):
            properties[f"bbox-{index}"] = bboxes[:, index]

    if "ellipse" in regionprops:
        properties["minor_axis_length"] = torch.stack(minor_axis_length)
        properties["major_axis_length"] = torch.stack(major_axis_length)
        if "orientation" in regionprops:
            properties["orientation"] = torch.stack(orientations)
    logger.debug(
        f"End: Extracting properties for frame {start_frame_idx}",
        extra={'index': start_frame_idx},
    )
    return properties
