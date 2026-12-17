"""Central configuration settings for the online background removal scripts."""

import logging
import os
from dataclasses import dataclass

from image_processing.device import get_device_info, get_torch_device

DEFAULT_MIN_AREA = 400
DEFAULT_MAX_AREA = 12500

# Same color as the hex code "#FFC300", but as an RGB tuple so that it can also
# be used for overlay images (e.g. [*MASK_COLOR, alpha])
MASK_COLOR = (255, 195, 0)
ELLIPSE_COLOR = "#2219B2"

PREVIEW_EVERY = 100  # Show a preview image every X frames

MAX_FILE_READ_THREADS = 4

FFMPEG_VCODEC = "libx264"
FFMPEG_PRESET = "fast"
FFMPEG_PIX_FMT = "yuv420p"

CONSOLE_LOG_LEVEL = logging.WARNING
FILE_LOG_LEVEL = logging.getLevelNamesMapping()[
    os.environ.get("BG_REMOVER_FILE_LOG_LEVEL", "INFO")
]

MAX_FFMPEG_PROCESSES = 4  # Maximum number of ffmpeg processes to run in parallel

FRAMES_PER_ZIP = 1_000_000  # a single zip file...

# CUDA if available, then MPS on Apple silicon, otherwise CPU
DEVICE = get_torch_device()
DEVICE_INFO = get_device_info()

TRACE = False

DEFAULT_BUFFERSIZE = 50


# Class to store settings, docs, type, and min/max (or options) for each parameter
@dataclass
class Setting:
    """Class to store settings, docs, type, and min/max (or options) for each parameter"""
    name: str
    doc: str
    type: type
    unit: str = None
    str_evaluate: bool = False
    zero_as_none: bool = False  # If True, 0 is treated as None
    min: float = None
    max: float = None
    options: list = None
    default: object = None


DEFAULT_TRACK_SETTINGS = {
    "package": "trackpy",
    "packages": {
        "trackpy": {
            "maximum_speed": Setting(
                name="maximum_speed",
                doc="The maximum speed at which features can move (will be translated into a maximum pixel distance between frames)",
                type=float,
                unit="µm/s",
                default=3000,
                min=0,
                max=10000,
            ),
            "memory": Setting(
                name="memory",
                doc="The maximum time during which a feature can vanish, then reappear nearby (will be converted into frames)",
                unit="s",
                default=0.5,
                type=float,
                min=0,
                max=10,
            ),
            "adaptive_stop": Setting(
                name="adaptive_stop",
                doc="If not None, when encountering an oversize subnet, retry by progressively reducing maximum_speed until the subnet is solvable. If maximum_speed becomes <= adaptive_stop, give up and raise a SubnetOversizeException.",
                zero_as_none=True,
                min=0,
                max=10000,
                unit="µm/s",
                default=0,
                type=float,
            ),
            "adaptive_step": Setting(
                name="adaptive_step",
                doc="Reduce search_range by multiplying it by this factor.",
                default=0.95,
                min=0,
                max=1.0,
                type=float,
            ),
            "neighbor_strategy": Setting(
                name="neighbor_strategy",
                doc="Algorithm used to identify nearby features. Default 'KDTree'.",
                type=str,
                default="KDTree",
                options=["KDTree", "BTree"],
            ),
            "link_strategy": Setting(
                name="link_strategy",
                doc="Algorithm used to resolve subnetworks of nearby particles. 'auto' uses hybrid (numba+recursive) if available. 'drop' causes particles in subnetworks to go unlinked.",
                type=str,
                default="auto",
                options=[
                    "recursive",
                    "nonrecursive",
                    "numba",
                    "hybrid",
                    "drop",
                    "auto",
                ],
            ),
        },
    }
}

DEFAULT_TRACK_SETTINGS["packages"]["norfair"] = {
    "maximum_speed": DEFAULT_TRACK_SETTINGS["packages"]["trackpy"]["maximum_speed"],
    "memory": DEFAULT_TRACK_SETTINGS["packages"]["trackpy"]["memory"],
    "initialization_delay": Setting(
        name="initialization_delay",
        doc="The time to wait before starting to track. It must be smaller than `memory` or otherwise the object would never be initialized.",
        type=float,
        min=0,
        max=10,
        unit="s",
        default=0.2,
    ),
}

__all__ = [
    "DEFAULT_MIN_AREA",
    "DEFAULT_MAX_AREA",
    "MASK_COLOR",
    "ELLIPSE_COLOR",
    "PREVIEW_EVERY",
    "MAX_FILE_READ_THREADS",
    "FFMPEG_VCODEC",
    "FFMPEG_PRESET",
    "FFMPEG_PIX_FMT",
    "CONSOLE_LOG_LEVEL",
    "FILE_LOG_LEVEL",
    "MAX_FFMPEG_PROCESSES",
    "FRAMES_PER_ZIP",
    "DEVICE",
    "DEVICE_INFO",
    "TRACE",
    "DEFAULT_BUFFERSIZE",
    "Setting",
    "DEFAULT_TRACK_SETTINGS",
]
