"""
Basketball action classifier: mosaic image -> R(2+1)D-18 -> event + focus.

Includes a self-contained R(2+1)D-18 video ResNet implementation based on
"A Closer Look at Spatiotemporal Convolutions for Action Recognition"
(Tran et al., 2018, https://arxiv.org/abs/1711.11248).
Pretrained weights are loaded from the PyTorch model hub (Kinetics-400).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
from torch.utils.data import DataLoader, SubsetRandomSampler
import torchvision.datasets as datasets
import torchvision.transforms as T

# Kinetics-400 normalization (used by R2+1D)
KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD = [0.22803, 0.22145, 0.216989]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class ClassifierConfig:
    num_classes: int = 6
    grid_dim: int = 7
    frame_size: int = 224
    display_frame_size: int = 448
    batch_size: int = 16
    num_epochs: int = 3
    learning_rate: float = 0.0005
    momentum: float = 0.9
    weight_decay: float = 1e-2
    val_split: float = 0.9
    num_workers: int = 8
    seed: int = 42
    focus_tolerance: float = 0.1
    data_root: str = "./data"
    model_dir: str = "./model_data"

    @property
    def seq_len(self) -> int:
        return self.grid_dim * self.grid_dim

    @property
    def mosaic_size(self) -> int:
        return self.grid_dim * self.frame_size


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ImageFolderWithPaths(datasets.ImageFolder):
    """ImageFolder that also returns file path and optional focus label."""

    def __init__(
        self,
        root: str,
        transform: Optional[T.Compose] = None,
        focus_dict: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(root, transform=transform)
        self._focus_dict = focus_dict or {}

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, float, str]:
        sample, target = super().__getitem__(index)
        path = self.imgs[index][0]
        focus = self._focus_dict.get(path, 0.5)
        return sample, target, focus, path


# ---------------------------------------------------------------------------
# R(2+1)D-18 Video ResNet — self-contained implementation
# Based on Tran et al. "A Closer Look at Spatiotemporal Convolutions for
# Action Recognition" (https://arxiv.org/abs/1711.11248)
# ---------------------------------------------------------------------------

_PRETRAINED_URLS = {
    "r2plus1d_18": "https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth",
}


class _Conv2Plus1D(nn.Sequential):
    """R(2+1)D factorized 3D convolution: spatial (1x3x3) then temporal (3x1x1)."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        mid_planes: int,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv3d(
                in_planes, mid_planes,
                kernel_size=(1, 3, 3), stride=(1, stride, stride),
                padding=(0, padding, padding), bias=False,
            ),
            nn.BatchNorm3d(mid_planes),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                mid_planes, out_planes,
                kernel_size=(3, 1, 1), stride=(stride, 1, 1),
                padding=(padding, 0, 0), bias=False,
            ),
        )

    @staticmethod
    def get_downsample_stride(stride: int) -> Tuple[int, int, int]:
        return (stride, stride, stride)


class _BasicBlock(nn.Module):
    """Two-layer residual block for 3D video ResNets."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        conv_builder: Type[_Conv2Plus1D],
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        mid = (inplanes * planes * 3 * 3 * 3) // (inplanes * 3 * 3 + 3 * planes)
        self.conv1 = nn.Sequential(
            conv_builder(inplanes, planes, mid, stride),
            nn.BatchNorm3d(planes),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            conv_builder(planes, planes, mid),
            nn.BatchNorm3d(planes),
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class _R2Plus1dStem(nn.Sequential):
    """R(2+1)D stem: spatial 1x7x7 conv then temporal 3x1x1 conv."""

    def __init__(self) -> None:
        super().__init__(
            nn.Conv3d(3, 45, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(45),
            nn.ReLU(inplace=True),
            nn.Conv3d(45, 64, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )


class VideoResNet(nn.Module):
    """
    Generic video ResNet backbone.

    For R(2+1)D-18 this is constructed with _Conv2Plus1D blocks, _R2Plus1dStem,
    BasicBlock, and layers=[2,2,2,2].
    """

    def __init__(
        self,
        block: Type[_BasicBlock],
        conv_builders: List[Type[_Conv2Plus1D]],
        layers: List[int],
        stem: Type[nn.Module],
        num_classes: int = 400,
    ) -> None:
        super().__init__()
        self.inplanes = 64

        self.stem = stem()
        self.layer1 = self._make_layer(block, conv_builders[0], 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, conv_builders[1], 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, conv_builders[2], 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, conv_builders[3], 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block: Type[_BasicBlock],
        conv_builder: Type[_Conv2Plus1D],
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion),
            )
        layer_list = [block(self.inplanes, planes, conv_builder, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layer_list.append(block(self.inplanes, planes, conv_builder))
        return nn.Sequential(*layer_list)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


def _build_r2plus1d_18(pretrained: bool = True) -> VideoResNet:
    """
    Construct R(2+1)D-18 (18-layer video ResNet with factorized convolutions).
    Optionally loads Kinetics-400 pretrained weights from PyTorch model hub.
    """
    model = VideoResNet(
        block=_BasicBlock,
        conv_builders=[_Conv2Plus1D] * 4,
        layers=[2, 2, 2, 2],
        stem=_R2Plus1dStem,
        num_classes=400,
    )
    if pretrained:
        state_dict = load_state_dict_from_url(
            _PRETRAINED_URLS["r2plus1d_18"], progress=True,
        )
        model.load_state_dict(state_dict)
    return model


# ---------------------------------------------------------------------------
# Action classifier model (wraps VideoResNet backbone)
# ---------------------------------------------------------------------------


class ActionClassifier(nn.Module):
    """Mosaic -> split frames -> R(2+1)D-18 -> event logits + focus prediction."""

    def __init__(self, config: ClassifierConfig, pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        seq_len = config.seq_len
        num_classes = config.num_classes

        backbone = _build_r2plus1d_18(pretrained=pretrained)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 1024)
        self.backbone = backbone

        self.event_head = nn.Sequential(
            nn.Linear(512, seq_len),
            nn.ReLU(inplace=True),
            nn.Linear(seq_len, num_classes),
        )
        self.focus_head = nn.Linear(512, 1)

        self._freeze_backbone_except_finetune()

    def _freeze_backbone_except_finetune(self) -> None:
        """Freeze stem and layer1; fine-tune layer2-4 and fc."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = (
                name.startswith(("layer2.", "layer3.", "layer4."))
                or name == "fc.weight"
                or name == "fc.bias"
            )

    def _mosaic_to_video(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, 3, T, frame_size, frame_size)."""
        g = self.config.grid_dim
        fs = self.config.frame_size
        frames = []
        for row in range(g):
            for col in range(g):
                crop = x[:, :, row * fs : (row + 1) * fs, col * fs : (col + 1) * fs]
                frames.append(crop)
        return torch.stack(frames, dim=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 3, mosaic_H, mosaic_W)
        Returns: (event_logits (B, num_classes), focus_pred (B, 1))
        """
        video = self._mosaic_to_video(x)
        fc_out = self.backbone(video)
        event_feat, focus_feat = torch.split(fc_out, [512, 512], dim=1)
        event_logits = self.event_head(event_feat)
        focus_pred = self.focus_head(focus_feat)
        return event_logits, focus_pred


# ---------------------------------------------------------------------------
# Transforms and data loaders
# ---------------------------------------------------------------------------


def build_transforms(
    config: ClassifierConfig,
) -> Tuple[T.Compose, T.Compose]:
    """Train (with optional augmentation) and eval transforms."""
    size = config.mosaic_size
    train_t = T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=KINETICS_MEAN, std=KINETICS_STD),
    ])
    eval_t = T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=KINETICS_MEAN, std=KINETICS_STD),
    ])
    return train_t, eval_t


def _load_focus_dict(data_root: str) -> Optional[Dict[str, float]]:
    path = os.path.join(data_root, "focus.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def create_data_loaders(
    config: ClassifierConfig,
) -> Tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """Build train, val, test loaders. Val split from training dir."""
    train_t, eval_t = build_transforms(config)
    data_root = config.data_root
    training_dir = os.path.join(data_root, "training")
    testing_dir = os.path.join(data_root, "testing")

    focus_dict = _load_focus_dict(data_root)
    if focus_dict is None:
        logger.warning("No focus.json in data_root; using default focus 0.5 for all samples.")

    train_dataset = ImageFolderWithPaths(root=training_dir, transform=train_t, focus_dict=focus_dict)
    n = len(train_dataset)
    indices = list(range(n))
    random.Random(config.seed).shuffle(indices)
    split_idx = int(n * config.val_split)
    train_indices, val_indices = indices[:split_idx], indices[split_idx:]

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=SubsetRandomSampler(train_indices),
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=SubsetRandomSampler(val_indices),
        num_workers=config.num_workers,
        pin_memory=True,
    )

    test_dataset = ImageFolderWithPaths(root=testing_dir, transform=eval_t, focus_dict=focus_dict)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def _focus_accuracy(
    event_correct: np.ndarray,
    pred_focus: np.ndarray,
    target_focus: np.ndarray,
    tolerance: float,
    num_classes: int,
    labels: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """Overall focus acc, min per-class focus acc, and per-class focus acc array."""
    correct = np.logical_and(event_correct, np.abs(pred_focus - target_focus) < tolerance)
    total = len(correct)
    overall = float(np.sum(correct)) / total if total else 0.0

    per_class_correct = np.zeros(num_classes)
    per_class_total = np.zeros(num_classes)
    for i in range(total):
        c = labels[i]
        per_class_total[c] += 1
        if correct[i]:
            per_class_correct[c] += 1
    per_class_acc = np.where(per_class_total > 0, per_class_correct / per_class_total, 0.0)
    min_acc = float(np.min(per_class_acc)) if np.any(per_class_total > 0) else 0.0
    return overall, min_acc, per_class_acc


def train_one_epoch(
    model: ActionClassifier,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    event_criterion: nn.Module,
    focus_criterion: nn.Module,
    device: torch.device,
    config: ClassifierConfig,
) -> Dict[str, float]:
    """One full pass over train and validation; returns dict of metrics."""
    model.train()
    train_event_loss = 0.0
    train_focus_loss = 0.0
    train_correct = 0
    train_total = 0
    train_focus_correct = 0

    for batch in train_loader:
        inputs, labels, focus, _ = batch
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        focus = focus.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad()
        event_logits, focus_pred = model(inputs)
        loss_event = event_criterion(event_logits, labels)
        loss_focus = focus_criterion(focus_pred, focus)
        loss = loss_event + loss_focus
        loss.backward()
        optimizer.step()

        train_event_loss += loss_event.item() * inputs.size(0)
        train_focus_loss += loss_focus.item() * inputs.size(0)
        _, pred = event_logits.max(1)
        train_correct += (pred == labels).sum().item()
        train_total += inputs.size(0)
        for i in range(inputs.size(0)):
            if pred[i] == labels[i] and abs(focus_pred[i].item() - focus[i].item()) < config.focus_tolerance:
                train_focus_correct += 1

    train_event_loss /= max(train_total, 1)
    train_focus_loss /= max(train_total, 1)
    train_event_acc = train_correct / max(train_total, 1)
    train_focus_acc = train_focus_correct / max(train_total, 1)

    # Validation
    val_metrics = evaluate(model, val_loader, event_criterion, focus_criterion, device, config)

    return {
        "train_event_loss": train_event_loss,
        "train_focus_loss": train_focus_loss,
        "train_event_acc": train_event_acc,
        "train_focus_acc": train_focus_acc,
        "val_event_loss": val_metrics["event_loss"],
        "val_event_acc": val_metrics["event_acc"],
        "val_focus_acc": val_metrics["focus_acc"],
        "val_focus_acc_min": val_metrics["focus_acc_min"],
    }


def evaluate(
    model: ActionClassifier,
    dataloader: DataLoader[Any],
    event_criterion: nn.Module,
    focus_criterion: nn.Module,
    device: torch.device,
    config: ClassifierConfig,
) -> Dict[str, Any]:
    """Compute event/focus loss, accuracies, and confusion matrix."""
    model.eval()
    event_loss_sum = 0.0
    focus_loss_sum = 0.0
    total = 0
    all_pred: list = []
    all_label: list = []
    all_pred_focus: list = []
    all_target_focus: list = []

    with torch.no_grad():
        for batch in dataloader:
            inputs, labels, focus, _ = batch
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            focus = focus.to(device, non_blocking=True).unsqueeze(1)

            event_logits, focus_pred = model(inputs)
            event_loss_sum += event_criterion(event_logits, labels).item() * inputs.size(0)
            focus_loss_sum += focus_criterion(focus_pred, focus).item() * inputs.size(0)
            total += inputs.size(0)
            _, pred = event_logits.max(1)
            # TODO: translate predicted class indices to human-readable
            # captions via an external event-to-phrase utility, e.g.:
            #   captions = [event_to_caption(class_names[p], paths[i])
            #               for i, p in enumerate(pred)]
            # to produce natural language descriptions for test output.
            all_pred.append(pred.cpu().numpy())
            all_label.append(labels.cpu().numpy())
            all_pred_focus.append(focus_pred.cpu().numpy().squeeze(1))
            all_target_focus.append(focus.cpu().numpy().squeeze(1))

    all_pred_np = np.concatenate(all_pred, axis=0)
    all_label_np = np.concatenate(all_label, axis=0)
    all_pred_focus_np = np.concatenate(all_pred_focus, axis=0)
    all_target_focus_np = np.concatenate(all_target_focus, axis=0)

    event_loss = event_loss_sum / max(total, 1)
    focus_loss = focus_loss_sum / max(total, 1)
    event_acc = (all_pred_np == all_label_np).mean()
    event_correct = all_pred_np == all_label_np
    focus_acc, focus_acc_min, focus_acc_per_class = _focus_accuracy(
        event_correct,
        all_pred_focus_np,
        all_target_focus_np,
        config.focus_tolerance,
        config.num_classes,
        all_label_np,
    )

    confusion = np.zeros((config.num_classes, config.num_classes), dtype=np.float64)
    for p, l in zip(all_pred_np, all_label_np):
        confusion[l, p] += 1

    return {
        "event_loss": event_loss,
        "focus_loss": focus_loss,
        "event_acc": float(event_acc),
        "focus_acc": focus_acc,
        "focus_acc_min": focus_acc_min,
        "focus_acc_per_class": focus_acc_per_class,
        "confusion_matrix": confusion,
        "n_samples": total,
    }


def train(config: ClassifierConfig) -> None:
    """Main training entry: data loaders, model, optimizer, loop, checkpoint by val focus acc."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = create_data_loaders(config)
    num_classes = len(train_loader.dataset.class_to_idx)
    if num_classes != config.num_classes:
        logger.warning("Dataset has %d classes; config.num_classes=%d. Using dataset count.", num_classes, config.num_classes)
    config_use = ClassifierConfig(**{**vars(config), "num_classes": num_classes})

    model = ActionClassifier(config_use).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    event_criterion = nn.CrossEntropyLoss()
    focus_criterion = nn.MSELoss()

    os.makedirs(config.model_dir, exist_ok=True)
    best_focus_acc_path = os.path.join(config.model_dir, "best_focus_acc.pt")
    best_model_path = os.path.join(config.model_dir, "best_model.pt")

    best_focus_acc = 0.0
    if os.path.isfile(best_focus_acc_path):
        best_focus_acc = float(torch.load(best_focus_acc_path))

    best_state: Optional[Dict[str, Any]] = None
    for epoch in range(1, config.num_epochs + 1):
        metrics = train_one_epoch(
            model, train_loader, val_loader, optimizer,
            event_criterion, focus_criterion, device, config_use,
        )
        logger.info(
            "Epoch %d/%d train_event_loss=%.4f train_focus_loss=%.4f train_event_acc=%.4f train_focus_acc=%.4f",
            epoch, config.num_epochs,
            metrics["train_event_loss"], metrics["train_focus_loss"],
            metrics["train_event_acc"], metrics["train_focus_acc"],
        )
        logger.info(
            "Epoch %d/%d val_event_loss=%.4f val_event_acc=%.4f val_focus_acc=%.4f val_focus_acc_min=%.4f",
            epoch, config.num_epochs,
            metrics["val_event_loss"], metrics["val_event_acc"],
            metrics["val_focus_acc"], metrics["val_focus_acc_min"],
        )
        if metrics["val_focus_acc_min"] > best_focus_acc:
            best_focus_acc = metrics["val_focus_acc_min"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_focus_acc, best_focus_acc_path)
            torch.save(best_state, best_model_path)
            logger.info("Saved best model (val focus acc min=%.4f).", best_focus_acc)

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info("Training done. Best validation focus acc (min)=%.4f", best_focus_acc)


def test(config: ClassifierConfig) -> None:
    """Load best model and run evaluation on test set."""
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = create_data_loaders(config)
    num_classes = len(test_loader.dataset.class_to_idx)
    config_use = ClassifierConfig(**{**vars(config), "num_classes": num_classes})

    model = ActionClassifier(config_use).to(device)
    best_model_path = os.path.join(config.model_dir, "best_model.pt")
    if not os.path.isfile(best_model_path):
        logger.error("No checkpoint at %s; run train first.", best_model_path)
        return
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    event_criterion = nn.CrossEntropyLoss()
    focus_criterion = nn.MSELoss()

    metrics = evaluate(model, test_loader, event_criterion, focus_criterion, device, config_use)
    logger.info(
        "Test event_loss=%.4f focus_loss=%.4f event_acc=%.4f focus_acc=%.4f focus_acc_min=%.4f",
        metrics["event_loss"], metrics["focus_loss"],
        metrics["event_acc"], metrics["focus_acc"], metrics["focus_acc_min"],
    )
    logger.info("Confusion matrix:\n%s", metrics["confusion_matrix"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basketball action classifier (R2+1D-18)")
    p.add_argument("--mode", choices=["train", "test"], default="train")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--model_dir", type=str, default="./model_data")
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = ClassifierConfig(
        data_root=args.data_root,
        model_dir=args.model_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    if args.mode == "train":
        train(config)
    else:
        test(config)
