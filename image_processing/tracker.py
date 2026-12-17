import collections
import concurrent
import glob
import gzip
import logging
import os
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from logging.handlers import RotatingFileHandler
from multiprocessing import Process

import imageio.v3 as imageio
import numpy as np
import pandas as pd
import torch

from image_processing.device import get_torch_device
from image_processing.regionprops import (
    calculate_axis_properties,
    determine_images,
    determine_labels,
    extract_properties,
)
from image_processing.trajectory_analysis import (
    calculate_features,
    mark_avoiding_reactions_from_motion,
    segments_from_table,
)

TRACK_IN_PARALLEL = 8
TRIES = 10  # Number of times to try tracking a frame before giving up

CONSOLE_LOG_LEVEL = logging.WARNING

FILE_LOG_LEVEL = logging.getLevelNamesMapping()[
    os.environ.get("BG_REMOVER_FILE_LOG_LEVEL", "INFO")
]

# Make sure that log messages always have an index
def default_index_filter(record: logging.LogRecord):
    record.index = record.index if hasattr(record, "index") else -1
    return record

def log_namer(name):
    return name + ".gz"

def log_rotator(source, dest):
    with open(source, 'rb') as f_in:
        with gzip.open(dest, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    os.remove(source)


# Module-level logger, same name as the one configured in Tracker.run() so that
# debug messages from module-level helpers end up in the tracking log file.
# regionprops.py uses the same logger name so its messages end up there too.
logger = logging.getLogger("image_processing.tracker")


@torch.no_grad
def otsu_intraclass_variance(image, thresholds):
    logger.debug("Start: Otsu intraclass variance")
    flat_image = image.reshape(-1)
    thresholds = torch.as_tensor(
        thresholds, device=flat_image.device, dtype=flat_image.dtype
    ).reshape(-1)

    if thresholds.numel() == 0:
        return thresholds

    above = flat_image.unsqueeze(0) >= thresholds[:, None]
    above_count = above.sum(dim=1)
    below_count = flat_image.numel() - above_count

    flat_image_2d = flat_image.unsqueeze(0)
    flat_image_sq_2d = flat_image_2d.square()
    above_sum = (above * flat_image_2d).sum(dim=1)
    above_sum_sq = (above * flat_image_sq_2d).sum(dim=1)

    total_sum = flat_image.sum()
    total_sum_sq = flat_image.square().sum()
    below_sum = total_sum - above_sum
    below_sum_sq = total_sum_sq - above_sum_sq

    above_mean = torch.where(above_count > 0, above_sum / above_count.clamp_min(1), 0.)

    below_mean = torch.where(below_count > 0, below_sum / below_count.clamp_min(1), 0.)

    above_var = above_sum_sq / above_count.clamp_min(1) - above_mean.square()
    below_var = below_sum_sq / below_count.clamp_min(1) - below_mean.square()

    total_count = thresholds.new_tensor(float(flat_image.numel()))
    above_weight = above_count.to(dtype=thresholds.dtype) / total_count
    below_weight = below_count.to(dtype=thresholds.dtype) / total_count

    intra_var = above_weight * above_var + below_weight * below_var
    logger.debug("End: Otsu intraclass variance")
    return intra_var.squeeze(0) if intra_var.numel() == 1 else intra_var


@torch.no_grad
def extract_patches_centroid_theta(image, boxes_float):
    """
    image:       (B, H, W) float tensor on GPU, values in [0, 1]
    boxes_float: list/tuple of length B with tensors/arrays of shape (Ni, 4)

    Returns a list (length B) with one dict per frame:
    mask               : (N, Hmax, Wmax) True where patch pixels are valid
    boxes_int          : (N, 4) rounded+clamped integer boxes (xyxy, x2/y2 exclusive)
    masked_image       : (H, W) uint8 image with only box pixels preserved
    centroid_global    : (N, 2) centroid in image coords (x, y)
    orientation        : (N,) orientation angle in radians
    major_axis_length  : (N,) major axis length of the thresholded intensity distribution
    minor_axis_length  : (N,) minor axis length of the thresholded intensity distribution
    """
    logger.debug("Start: Extracting patches, centroids and orientations")
    device = image.device
    work_dtype = torch.float32 if image.dtype in (torch.float16, torch.bfloat16) else image.dtype
    images = image.to(work_dtype)
    B, H, W = images.shape
    
    outputs = []
    for img, boxes in zip(images, boxes_float):
        if boxes.numel() == 0:
            outputs.append({
                "mask": torch.zeros((0, 0, 0), dtype=torch.bool, device=device),
                "boxes_int": torch.zeros((0, 4), dtype=torch.long, device=device),
                "masked_image": torch.ones((H, W), dtype=torch.uint8, device=device) * 255,
                "centroid": torch.zeros((0, 2), dtype=work_dtype, device=device),
                "orientation": torch.zeros((0,), dtype=work_dtype, device=device),
                "major_axis_length": torch.zeros((0,), dtype=work_dtype, device=device),
                "minor_axis_length": torch.zeros((0,), dtype=work_dtype, device=device),
            })
            continue

        N = boxes.shape[0]

        # 1) Round float boxes to integer pixel boxes
        b = torch.round(boxes).to(torch.long)
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

        # 2) Clamp to image bounds, enforce at least 1x1 box
        x1 = x1.clamp(0, W - 1)
        y1 = y1.clamp(0, H - 1)
        x2 = x2.clamp(1, W)
        y2 = y2.clamp(1, H)

        x2 = torch.maximum(x2, x1 + 1)
        y2 = torch.maximum(y2, y1 + 1)

        boxes_int = torch.stack([x1, y1, x2, y2], dim=1)

        widths = x2 - x1
        heights = y2 - y1
        Hmax = heights.max().to(int)
        Wmax = widths.max().to(int)

        # 3) Build padded batched patches tensor
        y_grid = torch.arange(Hmax, device=device, dtype=torch.long).view(1, Hmax, 1)   # local y
        x_grid = torch.arange(Wmax, device=device, dtype=torch.long).view(1, 1, Wmax)   # local x

        Y = y1.view(N, 1, 1) + y_grid   # absolute y indices
        X = x1.view(N, 1, 1) + x_grid   # absolute x indices

        mask = (y_grid < heights.view(N, 1, 1)) & (x_grid < widths.view(N, 1, 1))

        # Safe gather indices (masked-out values will be zeroed anyway)
        Yc = Y.clamp(0, H - 1)
        Xc = X.clamp(0, W - 1)

        patches = img[Yc, Xc] * mask.to(work_dtype)

        masked_image = torch.ones_like(img, dtype=work_dtype)
        idx = mask.nonzero(as_tuple=True)   # (n_idx, h_idx, w_idx)
        y_idx = Yc[idx[0], idx[1], 0]       # because Yc is (N,H,1)
        x_idx = Xc[idx[0], 0, idx[2]]       # because Xc is (N,1,W)
        vals = patches[idx]
        masked_image[y_idx, x_idx] = vals

        # 4) Batched local moments (using local patch coordinates)
        y_local = y_grid.to(work_dtype)
        x_local = x_grid.to(work_dtype)

        # Determine a threshold via Otsu's method.

        # Use only valid box pixels to avoid bias from zero padding.
        valid_pixels = patches[mask]
        threshold = compute_otsu_threshold(valid_pixels)
        patches[patches>threshold] = 0.0

        M00 = patches.sum(dim=(1, 2))
        M10 = (patches * y_local).sum(dim=(1, 2))
        M01 = (patches * x_local).sum(dim=(1, 2))

        valid_mass = M00 > 0
        safe_M00 = torch.where(valid_mass, M00, torch.ones_like(M00))
        invM00 = 1.0 / safe_M00
        cy = M10 * invM00
        cx = M01 * invM00

        # If thresholding removes all intensity from a patch, fall back to its box center.
        fallback_cy = (heights.to(work_dtype) - 1) * 0.5
        fallback_cx = (widths.to(work_dtype) - 1) * 0.5
        cy = torch.where(valid_mass, cy, fallback_cy)
        cx = torch.where(valid_mass, cx, fallback_cx)

        centered_y = y_local - cy[:, None, None]
        centered_x = x_local - cx[:, None, None]
        mu20 = (patches * centered_y.square()).sum(dim=(1, 2)) * invM00
        mu02 = (patches * centered_x.square()).sum(dim=(1, 2)) * invM00
        mu11 = (patches * centered_y * centered_x).sum(dim=(1, 2)) * invM00
        mu20 = torch.where(valid_mass, mu20, torch.zeros_like(mu20))
        mu02 = torch.where(valid_mass, mu02, torch.zeros_like(mu02))
        mu11 = torch.where(valid_mass, mu11, torch.zeros_like(mu11))

        # Rows increase downwards, so negate row/column covariance for Cartesian y.
        major_axis_length, minor_axis_length, theta = calculate_axis_properties(
            mu02, mu20, -mu11
        )
        theta = torch.where(valid_mass, theta, torch.full_like(theta, float("nan")))
        centroid_x = x1.to(work_dtype) + cx
        centroid_y = y1.to(work_dtype) + cy
        bbox_center_x = (x1.to(work_dtype) + x2.to(work_dtype)) * 0.5
        bbox_center_y = (y1.to(work_dtype) + y2.to(work_dtype)) * 0.5
        centroid_x = torch.where(valid_mass, centroid_x, bbox_center_x)
        centroid_y = torch.where(valid_mass, centroid_y, bbox_center_y)
        centroid_global_xy = torch.stack([centroid_x, centroid_y], dim=1)

        outputs.append({
            "mask": mask,
            "boxes_int": boxes_int,
            "masked_image": masked_image.mul(255).to(torch.uint8),
            "centroid": centroid_global_xy,
            "orientation": theta,
            "major_axis_length": major_axis_length,
            "minor_axis_length": minor_axis_length,
        })

    logger.debug("End: Extracting patches, centroids and orientations")
    return outputs

def compute_otsu_threshold(valid_pixels):
    logger.debug("Start: Computing Otsu threshold")
    threshold_range = (
        torch.arange(
            (torch.min(valid_pixels * 255) + 1).to(int),
            torch.max(valid_pixels * 255).to(int),
        )
        / 255.0
    )
    if threshold_range.numel() == 0:
        threshold = valid_pixels.max()
    else:
        threshold_scores = otsu_intraclass_variance(valid_pixels, threshold_range)
        threshold = threshold_range[torch.argmin(threshold_scores)]
    logger.debug(f"End: Computing Otsu threshold ({threshold})")
    return threshold


def load_z_model(path, device):
    logger.debug(f"Start: Loading z-model from '{path}'")
    # Exported program: contains the architecture, no class definition needed
    extra_files = {"input_size": ""}
    program = torch.export.load(path, extra_files=extra_files)
    model = program.module().to(device)
    model.input_size = int(extra_files["input_size"])
    logger.debug(f"End: Loading z-model from '{path}'")
    return model


class Tracker(Process):
    def __init__(self, pixel_size, min_area, max_area, target_folder, roi_size, features, track_tasks, link, zip_tracking_file, track_settings):
        super().__init__()
        self.pixel_size = pixel_size
        self.frame_rate = track_settings["frame_rate"]
        del track_settings["frame_rate"]
        self.min_area_pixels = min_area/pixel_size**2
        self.max_area_pixels = max_area/pixel_size**2
        self.target_folder = target_folder
        self.roi_size = roi_size
        self.link = link
        self.features = features
        self.zip_tracking_file = zip_tracking_file
        self.track_settings = track_settings
        props = ["bbox"]
        if 'ellipse' in features:
            props.append("ellipse")
        if 'orientation' in features:
            props.append("orientation")
        self.regionprops = tuple(props)
        self.device = get_torch_device()
        self.nn_features = {}
        for feature in (set(features) - set(['ellipse', 'orientation', 'movement'])):
            try:
                model = load_z_model(features[feature]["model-file"], self.device)
            except Exception as ex:
                warnings.warn(f"Could not load model for feature '{feature}': {ex}")
                continue
            column = features[feature]["column-name"]
            self.nn_features[feature] = {'model': model, "column": column}
        self.track_tasks = track_tasks
        self.columns = None
        self.cuda_stream = None
        self.start_time = None
        self.failure_counter = collections.defaultdict(int)
        self.logger = None

    def run(self):
        write_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="TrackerWriteThread")
        self.logger = logging.getLogger("image_processing.tracker")
        self.logger.setLevel(logging.DEBUG)
        _console_handler = logging.StreamHandler()
        _console_handler.setLevel(CONSOLE_LOG_LEVEL)
        _console_handler.setFormatter(logging.Formatter("%(asctime)s - %(threadName)s : %(levelname)s : %(message)s"))
        self.logger.addHandler(_console_handler)
        track_folder = os.path.join(self.target_folder, "tracking")
        os.makedirs(track_folder, exist_ok=True)
        log_fname = os.path.join(track_folder, f"log_{datetime.now().strftime('%Y%m%d_%H-%M-%S')}.log")
        log_file = RotatingFileHandler(log_fname, maxBytes=50_000_000, backupCount=10_000)
        log_file.rotator = log_rotator
        log_file.namer = log_namer
        log_file.setLevel(FILE_LOG_LEVEL)
        log_file.setFormatter(logging.Formatter("%(created)fs\t%(threadName)s\t%(levelname)s\t%(funcName)s:%(lineno)s\t%(index)d\t\"%(message)s\""))
        self.logger.addHandler(log_file)
        self.logger.addFilter(default_index_filter)
        self.logger.info("Tracker initialized")
        self.logger.info("Running with the following settings:")
        self.logger.info(f"Pixel size: {self.pixel_size:.2f} µm")
        self.logger.info(f"Frame rate: {self.frame_rate:.1f} fps")
        self.logger.info(f"Minimum area: {self.min_area_pixels:.0f} pixels")
        self.logger.info(f"Maximum area: {self.max_area_pixels:.0f} pixels")
        self.logger.info(f"Regionprops: {self.regionprops}")
        self.logger.info(f"Linking tracks: {self.link}")        

        stopped = False
        stop_after = None
        max_idx = -1
        self.start_time = time.time()
        processed = 0
        if self.device.type == "cuda":
            self.cuda_stream = torch.cuda.Stream(device=self.device)
        while not stopped or max_idx < stop_after:
            task = self.track_tasks.get()  # blocks until task is available

            if task['type'] == 'stop':
                epoch = task.get('epoch', -1)
                self.logger.info(f"Finishing up tracking tasks for epoch {epoch}")
                if not task.get('discard', False):
                    # make sure that all frames are processed
                    write_pool.shutdown(wait=True)
                    self.link_tracks(epoch, track_folder)
                self.track_tasks.task_done()
                if task['final']:
                    stopped = True
                    stop_after = task['last_idx']
                else:
                    # Create a new write pool
                    write_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="TrackerWriteThread")
                continue

            assert task['type'] == 'track', task
            if task.get('discard', False):
                self.track_tasks.task_done()
                continue

            processed += 1

            try:
                self.track_frame_objects(task, track_folder, write_pool)
                self.track_tasks.task_done()
                max_idx = max(task['idx'], max_idx)
            except Exception:
                self.logger.exception("Error while tracking objects, will try again", extra={'index': task['idx']})
                self.failure_counter[task['idx']] += 1
                self.track_tasks.task_done()
                if self.failure_counter[task['idx']] < TRIES:
                    self.track_tasks.put(task)  # re-queue the task
                else:
                    self.logger.error(f"Failed to track frame {task['idx']} after {TRIES} tries, giving up")
                    max_idx = max(task['idx'], max_idx)

        if not self.track_tasks.empty():
            try:
                self.logger.error(f"There are still {self.track_tasks.qsize()} tasks in the queue")
            except NotImplementedError:
                self.logger.error(f"There are still tasks in the queue")

        self.logger.debug(
            f"Processed {processed} frames in {time.time() - self.start_time:.2f} seconds, i.e. {processed / (time.time() - self.start_time):.1f} frames per second"
        )

    def track_frame_objects(self, task, track_folder, write_pool):
        idx, fname = task['idx'], task['fname']
        self.logger.debug(f"Start: Tracking frame {idx} from '{fname}'", extra={'index': idx})
        if self.cuda_stream is not None:
            with torch.cuda.stream(self.cuda_stream):  # do not block other CUDA operations
                self.logger.debug(f"Start: Reading frame from '{fname}'", extra={'index': idx})
                without_bg = torch.as_tensor(
                    np.array(imageio.imread(fname)), device=self.device
                )
                self.logger.debug(f"End: Reading frame from '{fname}'", extra={'index': idx})
                properties = self.track_objects(idx, without_bg)
        else:
            self.logger.debug(f"Start: Reading frame from '{fname}'", extra={'index': idx})
            without_bg = torch.as_tensor(
                np.array(imageio.imread(fname)), device=self.device
            )
            self.logger.debug(f"End: Reading frame from '{fname}'", extra={'index': idx})
            properties = self.track_objects(idx, without_bg)
        self.logger.debug("Start: Writing properties to file", extra={'index': idx})
        dataframe_properties = {
            key: value.detach().cpu().numpy()
            if isinstance(value, torch.Tensor)
            else value
            for key, value in properties.items()
        }
        df = pd.DataFrame(dataframe_properties).rename(
            columns={
                "centroid-0": "y",
                "centroid-1": "x",
                "major_axis_length": "length",
                "minor_axis_length": "width",
                "orientation": "angle",
            }
        )
        if self.columns is None:  # Note down columns once
            self.columns = list(df.columns)
        write_pool.submit(self.write_properties, track_folder, idx, df)
        self.logger.debug("End: Writing properties to file", extra={'index': idx})
        self.logger.debug(f"End: Tracking frame {idx}", extra={'index': idx})
        return idx

    def write_properties(self, track_folder, idx, df):
        self.logger.debug(f"Start: Writing properties for frame {idx} to file", extra={'index': idx})
        tracking_fname = f"frame_{idx:07d}.tsv"
        fname = os.path.join(track_folder, tracking_fname)
        df.to_csv(
            fname,
            columns=self.columns,
            mode="w",
            sep="\t",
            index=False,
            header=False,  # we don't write a header for easier merging later
            float_format="%.2f",
        )
        self.logger.debug(f"End: Writing properties for frame {idx} to file", extra={'index': idx})

    def apply_model(self, without_bg, model, input_size, properties, idx=-1, invert=True):
        self.logger.debug("Start: Applying model to objects", extra={'index': idx})
        half_size = input_size // 2
        slices = []
        for r, c in zip(properties['centroid-0'], properties['centroid-1']):
            patch = torch.full(
                (input_size, input_size),
                torch.iinfo(without_bg.dtype).max,
                dtype=without_bg.dtype,
                device=without_bg.device,
            )
            r_center, c_center = int(r.item()), int(c.item())
            r1 = max(0, r_center - half_size)
            r2 = min(r_center + half_size, without_bg.shape[0])
            c1 = max(0, c_center - half_size)
            c2 = min(c_center + half_size, without_bg.shape[1])
            r_shift = input_size - (r2 - r1)
            c_shift = input_size - (c2 - c1)
            patch[
                r_shift // 2 : r_shift // 2 + (r2 - r1),
                c_shift // 2 : c_shift // 2 + (c2 - c1),
            ] = without_bg[r1:r2, c1:c2]
            if invert:
                patch = torch.iinfo(without_bg.dtype).max - patch
            slices.append(patch)
        slice_stack = torch.stack(slices, dim=0)[:, None].to(torch.float32)
        with torch.no_grad():
            result = model(slice_stack)
        self.logger.debug("End: Applying model to objects", extra={'index': idx})
        return result

    def track_objects(self, idx, without_bg):
        # 'labels' is just passed through to avoid re-allocating memory
        self.logger.debug(f"Start: Tracking objects in frame {idx}", extra={'index': idx})
        labels = determine_labels(
            without_bg, self.min_area_pixels, self.max_area_pixels, frame_idx=idx
        )
        images, objects, indices_all = determine_images(labels, frame_idx=idx)
        properties = extract_properties(idx, images, objects, indices_all, self.regionprops)
        for nn_feature, nn_data in self.nn_features.items():
            model = nn_data["model"]
            input_size = model.input_size
            if properties["centroid-0"].numel() == 0:
                properties[nn_data["column"]] = torch.empty(
                    0, dtype=torch.float32, device=without_bg.device
                )
                continue
            model_prediction = self.apply_model(
                without_bg, model, input_size, properties, idx=idx
            )
            properties[nn_data["column"]] = torch.as_tensor(
                model_prediction, device=without_bg.device
            ).reshape(-1)
        self.logger.debug(f"End: Tracking objects in frame {idx}", extra={'index': idx})
        return properties

    def link_tracks(self, epoch, track_folder):
        self.logger.debug(f"Start: Linking tracks for epoch {epoch}", extra={'index': -1})
        # Merge all files into one
        if epoch != -1:
            tracking_fname = os.path.join(track_folder, f"tracking_{epoch:07d}_unlinked_{self.frame_rate:.1f}_fps_{self.pixel_size:.2f}_um.tsv")
        else:
            tracking_fname = os.path.join(track_folder, f"tracking_unlinked_{self.frame_rate:.1f}_fps_{self.pixel_size:.2f}_um.tsv")
        if not os.path.exists(tracking_fname):
            self.logger.info(f"Linking tracks for epoch {epoch}, first concatenating all files")
            track_files = sorted(glob.glob(os.path.join(track_folder, "frame_*.tsv")))
            try:
                with open(tracking_fname, "w") as merged_file:
                    # Write header
                    merged_file.write("\t".join(self.columns) + "\n")
                    # Concatenate all files
                    for track_file in track_files:
                        with open(track_file, "r") as f:
                            shutil.copyfileobj(f, merged_file)
            except Exception:
                self.logger.exception(f"Error while merging tracking files for epoch {epoch}, keeping individual files")
                return
        
            self.logger.debug("Start: Deleting individual files")
            for track_file in track_files:
                os.remove(track_file)
            self.logger.debug("End: Deleting individual files")
        else:
            self.logger.info(f"Linking tracks for epoch {epoch}, using existing file {tracking_fname}")

        if self.link:
            cells_df = pd.read_csv(tracking_fname, sep="\t")
            try:
                self.logger.info(f"Linking tracks for epoch {epoch}")
                linked = self.link_wrapper(cells_df)                
                if 'movement' in self.features:
                    segments = segments_from_table(linked)
                    self.logger.debug(f"Start: Calculating features over {len(segments)} segments")
                    with concurrent.futures.ProcessPoolExecutor() as executor:
                        segments = executor.map(calculate_features, segments)
                        segments = executor.map(mark_avoiding_reactions_from_motion, segments)
                    linked = pd.concat(segments)
                    linked.sort_values(by='frame')
                    self.logger.debug("End: Calculating features")
                    if epoch != -1:
                        linked_fname = os.path.join(track_folder, f"tracking_{epoch:07d}_linked_with_features_{self.frame_rate:.1f}_fps_1_um.tsv")
                    else:
                        linked_fname = os.path.join(track_folder, f"tracking_linked_with_features_{self.frame_rate:.1f}_fps_1_um.tsv")
                else:
                    if epoch != -1:
                        linked_fname = os.path.join(track_folder, f"tracking_{epoch:07d}_linked_{self.frame_rate:.1f}_fps_1_um.tsv")
                    else:
                        linked_fname = os.path.join(track_folder, f"tracking_linked_{self.frame_rate:.1f}_fps_1_um.tsv")
                # ↑ Note that the filename states 1_um, since linked tracks are already scaled to µm
                if self.zip_tracking_file:
                    linked_fname += ".gz"
                linked.to_csv(linked_fname, sep="\t", index=False, float_format="%.2f")
                self.logger.info(f"linking tracks for epoch {epoch} done, linked tracks saved to {linked_fname}")
            except Exception:
                self.logger.exception(f"Linking tracks for epoch {epoch} failed")
        self.logger.debug(f"End: Linking tracks for epoch {epoch}", extra={'index': -1})

    def link_wrapper(self, df):
        self.logger.debug("Start: Linking tracks with wrapper", extra={'index': -1})
        package = self.track_settings["package"]
        settings = dict(self.track_settings[package])
        # Preparations common to all packages
        # 1. Scale the coordinates and lengths to µm
        df[["x", "y", "bbox-0", "bbox-1", "bbox-2", "bbox-3"]] *= self.pixel_size
        if "length" in df.columns:
            df[["length", "width"]] *= self.pixel_size

        # 2. Convert search range and memory to µm and frames
        search_range = settings["maximum_speed"] / self.frame_rate
        memory = int(round(settings["memory"] * self.frame_rate))
        del settings["maximum_speed"]
        del settings["memory"]
        if package == "trackpy":
            import trackpy as tp
            if settings["adaptive_stop"] == 0:
                adaptive_stop = None
            else:
                adaptive_stop = settings["adaptive_stop"] / self.frame_rate
            del settings["adaptive_stop"]
            self.logger.info(f"Linking tracks with Trackpy, search_range={search_range}, memory={memory}, adaptive_stop={adaptive_stop}, {' '.join(f'{k}={v}' for k, v in settings.items())}")
            result = tp.link(df, search_range=search_range, memory=memory, adaptive_stop=adaptive_stop, **settings)
            result.rename(columns={"particle": "id"}, inplace=True)

        elif package == "norfair":
            import norfair
            initialization_delay = int(round(settings["initialization_delay"] * self.frame_rate))
            del settings["initialization_delay"]
            self.logger.info(f"Linking tracks with Norfair, distance_threshold={search_range}, hit_counter_max={memory}, initialization_delay={initialization_delay}, {' '.join(f'{k}={v}' for k, v in settings.items())}")
            tracker = norfair.Tracker(
                distance_function="mean_euclidean",
                distance_threshold=search_range,
                initialization_delay=initialization_delay,
                hit_counter_max=memory,
            )
            output = []
            for frame, rows in df.groupby('frame'):
                norfair_detections = [norfair.Detection(points=np.array([row['x'], row['y']]), data=row) for _, row in rows.iterrows()]
                tracked_objects = tracker.update(detections=norfair_detections)
                for object in tracked_objects:
                    last_detection = object.last_detection.data
                    if last_detection['frame'] == frame: ## the last detection could be far in the past
                        row = last_detection.to_dict()
                        row.update({'id' : object.id})
                        output.append(row)
            result = pd.DataFrame(output)
        else:
            raise ValueError(f"Unknown tracking package '{package}'")
        self.logger.debug("End: Linking tracks with wrapper", extra={'index': -1})
        return result
