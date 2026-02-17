"""
VGG-16 feature extractor for basketball video captioning.

Reads mosaic PNG images (grid_dim x grid_dim of frame_size x frame_size frames),
splits them into individual frames, extracts 4096-dim features from the penultimate
FC layer of pretrained VGG-16, and saves (seq_len, feature_dim) .npy files for
consumption by a Transformer video captioner.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Kinetics-400 normalization (RGB)
KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD = [0.22803, 0.22145, 0.216989]

logger = logging.getLogger(__name__)


@dataclass
class ExtractorConfig:
    """Configuration for the VGG feature extractor."""

    grid_dim: int = 7
    frame_size: int = 224
    feature_dim: int = 4096
    batch_size: int = 16
    num_workers: int = 8
    source_dir: str = "./data/training"
    output_dir: str = "./features/training"

    @property
    def seq_len(self) -> int:
        return self.grid_dim * self.grid_dim

    @property
    def mosaic_size(self) -> int:
        return self.grid_dim * self.frame_size


class ImageFolderWithPaths(ImageFolder):
    """ImageFolder that also returns the path of each sample."""

    def __getitem__(self, index: int):
        sample, target = super().__getitem__(index)
        path: str = self.imgs[index][0]
        return sample, target, path


def build_transforms(config: ExtractorConfig) -> transforms.Compose:
    """Build transform pipeline: resize mosaic, ToTensor, Kinetics-400 normalize."""
    return transforms.Compose([
        transforms.Resize((config.mosaic_size, config.mosaic_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=KINETICS_MEAN, std=KINETICS_STD),
    ])


class VGGFeatureExtractor:
    """
    Extracts 4096-dim VGG-16 features from mosaic images via a hook on
    the penultimate FC layer (classifier[3]).
    """

    def __init__(self, config: ExtractorConfig, device: Optional[torch.device] = None) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._activations: list[torch.Tensor] = []
        self._model, self._hook_handle = self._build_model_and_hook()

    def _build_model_and_hook(self) -> tuple[torch.nn.Module, torch.utils.hooks.RemovableHandle]:
        """Load pretrained VGG-16 and register hook on classifier[3] (4096-dim FC)."""
        try:
            weights = getattr(models, "VGG16_Weights", None)
            if weights is not None:
                model = models.vgg16(weights=weights.IMAGENET1K_V1)
            else:
                model = models.vgg16(pretrained=True)
        except (AttributeError, TypeError):
            model = models.vgg16(pretrained=True)

        model = model.to(self.device)
        model.eval()

        penultimate_fc = model.classifier[3]
        buffer: list[torch.Tensor] = []
        self._activations = buffer

        def hook(module: torch.nn.Module, input: tuple, output: torch.Tensor) -> None:
            buffer.append(output.detach())

        handle = penultimate_fc.register_forward_hook(hook)
        return model, handle

    def _split_mosaic_into_frames(self, mosaic: torch.Tensor) -> torch.Tensor:
        """Split a single mosaic tensor (3, H, W) into (seq_len, 3, frame_size, frame_size)."""
        g = self.config.grid_dim
        fs = self.config.frame_size
        frames: list[torch.Tensor] = []
        for r in range(g):
            for c in range(g):
                cell = mosaic[
                    :,
                    r * fs : (r + 1) * fs,
                    c * fs : (c + 1) * fs,
                ]
                frames.append(cell)
        return torch.stack(frames, dim=0)

    def extract_from_mosaic(self, mosaic_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract features from a single mosaic image tensor.

        Args:
            mosaic_tensor: Shape (3, H, W), already normalized. H,W should be
                grid_dim * frame_size.

        Returns:
            Numpy array of shape (seq_len, feature_dim).
        """
        self._activations.clear()
        frames = self._split_mosaic_into_frames(mosaic_tensor)
        # (seq_len, 3, frame_size, frame_size)
        frames = frames.to(self.device)
        with torch.no_grad():
            _ = self._model(frames)
        if not self._activations:
            raise RuntimeError("Hook did not capture activations.")
        feats = self._activations[0]
        self._activations.clear()
        return feats.cpu().numpy()

    def extract_and_save(
        self,
        dataloader: DataLoader,
        output_dir: str,
    ) -> None:
        """
        Process all images from the dataloader and save one .npy per mosaic.
        Output paths mirror source structure: output_dir/classname/basename.npy.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        total = 0
        for batch_mosaics, batch_labels, batch_paths in dataloader:
            for i in range(batch_mosaics.size(0)):
                mosaic = batch_mosaics[i]
                path = batch_paths[i]
                # Preserve class/filename structure: output_dir/classname/basename.npy
                p = Path(path)
                parts = p.parts
                if len(parts) >= 2:
                    class_name, filename = parts[-2], parts[-1]
                    out_file = output_path / class_name / Path(filename).with_suffix(".npy")
                else:
                    out_file = output_path / p.with_suffix(".npy").name
                out_file.parent.mkdir(parents=True, exist_ok=True)
                feats = self.extract_from_mosaic(mosaic)
                np.save(out_file, feats)
                # TODO: retrieve a caption for this sample via an external
                # event-to-phrase utility, e.g.:
                #   caption = event_to_caption(class_name, path)
                # and accumulate into a caption manifest alongside the .npy
                # features, to serve as training data for the video captioner.
                total += 1
        logger.info("Saved %d feature files to %s", total, output_dir)

    def __enter__(self) -> VGGFeatureExtractor:
        return self

    def __exit__(self, *args: object) -> None:
        self._hook_handle.remove()


def build_dataloader(config: ExtractorConfig) -> DataLoader:
    """Build DataLoader over source_dir using ImageFolderWithPaths and config transforms."""
    transform = build_transforms(config)
    dataset = ImageFolderWithPaths(root=config.source_dir, transform=transform)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract VGG-16 features from mosaic images for video captioning."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="./data/training",
        help="Directory of mosaic images (ImageFolder layout: class/subdir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./features/training",
        help="Directory where .npy feature files are written.",
    )
    parser.add_argument(
        "--grid-dim",
        type=int,
        default=7,
        help="Grid dimension (seq_len = grid_dim * grid_dim).",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=224,
        help="Spatial size of each frame in the mosaic.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for the dataloader.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = ExtractorConfig(
        grid_dim=args.grid_dim,
        frame_size=args.frame_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        source_dir=args.source_dir,
        output_dir=args.output_dir,
    )

    logger.info("Source: %s", config.source_dir)
    logger.info("Output: %s", config.output_dir)
    logger.info("Mosaic size: %dx%d, seq_len=%d", config.mosaic_size, config.mosaic_size, config.seq_len)

    dataloader = build_dataloader(config)
    with VGGFeatureExtractor(config) as extractor:
        extractor.extract_and_save(dataloader, config.output_dir)

    logger.info("Done.")


if __name__ == "__main__":
    main()
