"""
Video-to-mosaic converter for basketball action recognition.

Samples frames from an MP4 clip into a grid mosaic image (e.g. 7x7 = 49 frames)
for use as input to a 3D ConvNet classifier.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

logger = logging.getLogger(__name__)


@dataclass
class MosaicConfig:
    """Configuration for video-to-mosaic conversion and extraction."""

    grid_dim: int = field(default=7, metadata={"help": "Grid side length (e.g. 7 → 49 frames)"})
    frame_size: int = field(default=224, metadata={"help": "Height/width of each frame in the mosaic"})
    display_frame_size: int = field(
        default=448,
        metadata={"help": "Frame size used for visualization (e.g. when extracting for display)"},
    )


def _uniform_frame_indices(total_frames: int, num_samples: int) -> np.ndarray:
    """Return evenly spaced frame indices in [0, total_frames)."""
    if total_frames == 0:
        return np.array([], dtype=np.int64)
    if num_samples >= total_frames:
        return np.arange(total_frames, dtype=np.int64)
    indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=np.int64)
    return indices


def convert_video_to_mosaic(
    video_path: str,
    output_path: str,
    config: MosaicConfig | None = None,
) -> bool:
    """
    Convert an MP4 video to a single mosaic PNG by uniform frame sampling.

    Opens the video, samples grid_dim² frames uniformly, resizes each to
    (frame_size, frame_size), tiles them with make_grid, and saves as PNG.

    Args:
        video_path: Path to the input MP4 file.
        output_path: Path for the output mosaic PNG.
        config: MosaicConfig; uses defaults if None.

    Returns:
        True on success, False on failure (e.g. cannot open video, too few frames).
    """
    cfg = config or MosaicConfig()
    n_frames = cfg.grid_dim * cfg.grid_dim

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Cannot open video: %s", video_path)
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        logger.error("Video has no frames: %s", video_path)
        cap.release()
        return False

    indices = _uniform_frame_indices(total_frames, n_frames)
    frames_list: list[torch.Tensor] = []
    idx_pos = 0
    frame_idx = -1

    while True:
        ret, bgr = cap.read()
        if not ret or bgr is None:
            break
        frame_idx += 1
        if idx_pos < len(indices) and frame_idx == int(indices[idx_pos]):
            # Resize to (frame_size, frame_size), HWC → CHW, [0,255] float for make_grid
            resized = cv2.resize(bgr, (cfg.frame_size, cfg.frame_size))
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            frames_list.append(tensor)
            idx_pos += 1
        if len(frames_list) >= n_frames:
            break

    cap.release()

    if len(frames_list) < n_frames:
        logger.warning(
            "Only collected %d frames (need %d) for %s; padding with last frame",
            len(frames_list),
            n_frames,
            video_path,
        )
        last = frames_list[-1] if frames_list else torch.zeros(3, cfg.frame_size, cfg.frame_size)
        while len(frames_list) < n_frames:
            frames_list.append(last)

    # Take exactly n_frames (in case we oversampled)
    frames_list = frames_list[:n_frames]
    stack = torch.stack(frames_list, dim=0)
    grid = make_grid(stack, nrow=cfg.grid_dim, padding=0)
    # CHW, [0,1] → HWC, [0,255] uint8
    # Grid is BGR (frames came from cv2); save as-is.
    grid_np = (grid.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(output_path, grid_np):
        logger.error("Failed to write mosaic: %s", output_path)
        return False
    logger.info("Saved mosaic %s (%d frames)", output_path, n_frames)
    return True


def extract_frame_from_mosaic(
    mosaic_path: str,
    frame_index: int,
    output_path: str | None = None,
    config: MosaicConfig | None = None,
) -> np.ndarray:
    """
    Extract a single frame from a mosaic PNG by index.

    Args:
        mosaic_path: Path to the mosaic PNG.
        frame_index: Linear index 0 .. grid_dim² - 1 (row-major).
        output_path: If set, save the extracted frame to this path.
        config: MosaicConfig; uses defaults if None.

    Returns:
        Extracted frame as numpy array (H, W, 3) BGR, or empty array on error.
    """
    cfg = config or MosaicConfig()
    n_cells = cfg.grid_dim * cfg.grid_dim
    if frame_index < 0 or frame_index >= n_cells:
        logger.error("frame_index %d out of range [0, %d)", frame_index, n_cells)
        return np.array([])

    mosaic_bgr = cv2.imread(mosaic_path)
    if mosaic_bgr is None:
        logger.error("Cannot read mosaic: %s", mosaic_path)
        return np.array([])

    row = frame_index // cfg.grid_dim
    col = frame_index % cfg.grid_dim
    y0 = row * cfg.frame_size
    x0 = col * cfg.frame_size
    frame = mosaic_bgr[y0 : y0 + cfg.frame_size, x0 : x0 + cfg.frame_size].copy()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(output_path, frame):
            logger.info("Saved extracted frame to %s", output_path)
        else:
            logger.error("Failed to write frame: %s", output_path)

    return frame


def batch_convert(
    source_dir: str,
    dest_dir: str,
    categories: list[str],
    config: MosaicConfig | None = None,
) -> None:
    """
    Convert all MP4 files under source_dir/category to mosaics in dest_dir/category.

    Walks each category subdirectory, finds .mp4 files, and writes corresponding
    .png mosaics under dest_dir preserving the same directory structure.

    Args:
        source_dir: Root directory containing category subdirs with .mp4 files.
        dest_dir: Root directory for output mosaic PNGs.
        categories: List of category folder names (e.g. ['dunk-pxp', 'layupshot-pxp']).
        config: MosaicConfig; uses defaults if None.
    """
    cfg = config or MosaicConfig()
    source = Path(source_dir)
    dest = Path(dest_dir)

    for category in categories:
        src_cat = source / category
        dst_cat = dest / category
        if not src_cat.is_dir():
            logger.warning("Source category directory not found: %s", src_cat)
            continue
        vid_paths = list(src_cat.glob("*.mp4"))
        for vpath in vid_paths:
            out_path = dst_cat / vpath.with_suffix(".png").name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            convert_video_to_mosaic(str(vpath), str(out_path), config=cfg)


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Convert MP4 clips to mosaic PNGs for action recognition.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # convert: single video → mosaic
    p_convert = subparsers.add_parser("convert", help="Convert one video to a mosaic PNG")
    p_convert.add_argument("video_path", help="Input MP4 path")
    p_convert.add_argument("output_path", help="Output mosaic PNG path")
    p_convert.add_argument("--grid-dim", type=int, default=7, help="Grid dimension (default: 7)")
    p_convert.add_argument("--frame-size", type=int, default=224, help="Frame size in mosaic (default: 224)")
    p_convert.add_argument(
        "--display-frame-size",
        type=int,
        default=448,
        help="Display frame size for visualization (default: 448)",
    )

    # extract: mosaic → single frame
    p_extract = subparsers.add_parser("extract", help="Extract one frame from a mosaic PNG")
    p_extract.add_argument("mosaic_path", help="Input mosaic PNG path")
    p_extract.add_argument("frame_index", type=int, help="Frame index (0 .. grid_dim² - 1)")
    p_extract.add_argument("-o", "--output", dest="output_path", default=None, help="Save extracted frame here")
    p_extract.add_argument("--grid-dim", type=int, default=7, help="Grid dimension (default: 7)")
    p_extract.add_argument("--frame-size", type=int, default=224, help="Frame size in mosaic (default: 224)")
    p_extract.add_argument("--display-frame-size", type=int, default=448, help="Display frame size (default: 448)")

    # batch: directory of categories → mosaics
    p_batch = subparsers.add_parser("batch", help="Convert all MP4s in category dirs to mosaics")
    p_batch.add_argument("source_dir", help="Root directory containing category subdirs")
    p_batch.add_argument("dest_dir", help="Output root directory for mosaic PNGs")
    p_batch.add_argument(
        "categories",
        nargs="+",
        help="Category folder names (e.g. dunk-pxp layupshot-pxp)",
    )
    p_batch.add_argument("--grid-dim", type=int, default=7, help="Grid dimension (default: 7)")
    p_batch.add_argument("--frame-size", type=int, default=224, help="Frame size (default: 224)")
    p_batch.add_argument("--display-frame-size", type=int, default=448, help="Display frame size (default: 448)")

    args = parser.parse_args()
    config = MosaicConfig(
        grid_dim=args.grid_dim,
        frame_size=args.frame_size,
        display_frame_size=getattr(args, "display_frame_size", 448),
    )

    if args.command == "convert":
        ok = convert_video_to_mosaic(args.video_path, args.output_path, config=config)
        raise SystemExit(0 if ok else 1)

    if args.command == "extract":
        arr = extract_frame_from_mosaic(
            args.mosaic_path,
            args.frame_index,
            output_path=args.output_path,
            config=config,
        )
        if arr.size == 0:
            raise SystemExit(1)
        if args.output_path:
            logger.info("Extracted frame saved to %s", args.output_path)
        raise SystemExit(0)

    if args.command == "batch":
        batch_convert(args.source_dir, args.dest_dir, args.categories, config=config)
        raise SystemExit(0)


if __name__ == "__main__":
    _main()
