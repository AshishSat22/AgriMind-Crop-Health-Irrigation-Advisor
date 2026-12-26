"""Plant Disease CNN Pipeline: Transfer learning (MobileNetV2/EfficientNet-B0) + Grad-CAM."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.config import DL_CFG, FIGURES_DIR, ensure_directories
from src.dl.download_plantvillage import IMAGE_EXTENSIONS, prepare_plantvillage_dataset
from src.dl.gradcam import generate_gradcam_overlay
from src.utils import get_logger, load_json, save_csv, save_figure, save_json, set_global_seed

logger = get_logger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class LeafPathDataset(Dataset):
    """PyTorch Dataset backed by explicit (image_path, class_idx) samples."""

    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label


def build_transforms(image_size: int = DL_CFG.image_size) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training (augmented) and evaluation image transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_disease_model(
    num_classes: int,
    backbone: str = DL_CFG.backbone,
    pretrained: bool = True,
) -> nn.Module:
    """Build a MobileNetV2 or EfficientNet-B0 classifier with fine-tunable top blocks."""
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            model = models.efficientnet_b0(weights=weights)
        except Exception as exc:
            logger.warning("Could not load pretrained EfficientNet-B0 weights (%s); using random init.", exc)
            model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        # Freeze early blocks, fine-tune last 3 blocks + classifier
        for param in model.features[:-3].parameters():
            param.requires_grad = False
        return model

    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    try:
        model = models.mobilenet_v2(weights=weights)
    except Exception as exc:
        logger.warning("Could not load pretrained MobileNetV2 weights (%s); using random init.", exc)
        model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    # Freeze early feature blocks; keep last 5 inverted residual blocks + classifier trainable
    for param in model.features[:-5].parameters():
        param.requires_grad = False
    return model


def _collect_samples(dataset_dir: Path, max_classes: int) -> tuple[list[tuple[Path, int]], list[str]]:
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
    class_dirs = class_dirs[:max_classes]
    class_names = [d.name for d in class_dirs]
    samples: list[tuple[Path, int]] = []
    for idx, cdir in enumerate(class_dirs):
        files = sorted(
            [f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
        )
        for f in files:
            samples.append((f, idx))
    return samples, class_names


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    n = max(1, len(all_targets))
    y_true = np.asarray(all_targets, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return total_loss / n, acc, macro_f1, y_true, y_pred


def _plot_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title("CNN Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    ax2.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
    ax2.set_title("CNN Training & Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.3)

    save_figure(fig, out_path)


def _plot_dl_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    short_names = [c.replace("___", "\n") for c in class_names]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        ax=ax,
    )
    ax.set_title("Plant Disease CNN Confusion Matrix (Test Split)", fontsize=13)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=30, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    save_figure(fig, out_path)


def _save_gradcam_samples_figure(
    model: nn.Module,
    test_samples: list[tuple[Path, int]],
    class_names: list[str],
    eval_tf: transforms.Compose,
    device: torch.device,
    out_path: Path,
    num_samples: int = 4,
) -> None:
    """Generate a report-ready grid comparing original leaf images and Grad-CAM overlays."""
    # Pick diverse classes
    chosen: list[tuple[Path, int]] = []
    seen_classes: set[int] = set()
    for path, lbl in test_samples:
        if lbl not in seen_classes:
            chosen.append((path, lbl))
            seen_classes.add(lbl)
        if len(chosen) >= num_samples:
            break

    fig, axes = plt.subplots(len(chosen), 2, figsize=(7, 3 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (img_path, true_idx) in enumerate(chosen):
        with Image.open(img_path) as im:
            orig = im.convert("RGB")
        tensor = eval_tf(orig).unsqueeze(0).to(device)
        _, overlay, pred_idx, probs = generate_gradcam_overlay(model, tensor, orig)

        axes[row_idx, 0].imshow(orig)
        axes[row_idx, 0].set_title(f"True: {class_names[true_idx]}", fontsize=8)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title(
            f"Grad-CAM | Pred: {class_names[pred_idx]} ({probs[pred_idx]:.2f})",
            fontsize=8,
        )
        axes[row_idx, 1].axis("off")

    fig.suptitle("Plant Disease Grad-CAM Explainability Samples", fontsize=12)
    save_figure(fig, out_path)


def train_and_evaluate_disease_cnn(
    allow_download: bool = True,
    epochs: int = DL_CFG.epochs,
    batch_size: int = DL_CFG.batch_size,
    backbone: str = DL_CFG.backbone,
    pretrained: bool = True,
    seed: int = DL_CFG.random_state,
) -> dict[str, Any]:
    """Train, early-stop, evaluate, and persist the Plant Disease CNN + Grad-CAM samples."""
    ensure_directories()
    set_global_seed(seed)

    dataset_dir, dataset_source = prepare_plantvillage_dataset(
        dest_dir=DL_CFG.dataset_dir,
        allow_download=allow_download,
        max_classes=DL_CFG.max_classes,
    )
    samples, class_names = _collect_samples(dataset_dir, max_classes=DL_CFG.max_classes)
    labels = [lbl for _, lbl in samples]

    train_val_samples, test_samples = train_test_split(
        samples, test_size=0.15, stratify=labels, random_state=seed
    )
    tv_labels = [lbl for _, lbl in train_val_samples]
    train_samples, val_samples = train_test_split(
        train_val_samples, test_size=0.1765, stratify=tv_labels, random_state=seed
    )

    train_tf, eval_tf = build_transforms(DL_CFG.image_size)
    train_loader = DataLoader(
        LeafPathDataset(train_samples, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        LeafPathDataset(val_samples, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        LeafPathDataset(test_samples, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_disease_model(
        num_classes=len(class_names),
        backbone=backbone,
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=DL_CFG.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1_macro": [],
    }
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            correct += int((torch.argmax(logits, dim=1) == targets).sum().item())
            total += images.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_loss, val_acc, val_f1, _, _ = _evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_f1_macro"].append(round(val_f1, 4))

        logger.info(
            "Epoch %d/%d | train_loss=%.4f train_acc=%.3f | val_loss=%.4f val_acc=%.3f val_f1=%.3f",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_f1,
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= DL_CFG.patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    model.load_state_dict(best_weights)
    test_loss, test_acc, test_f1, y_true, y_pred = _evaluate_loader(
        model, test_loader, criterion, device
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = [
        {
            "class_name": cname,
            "precision": round(float(report_dict[cname]["precision"]), 4),
            "recall": round(float(report_dict[cname]["recall"]), 4),
            "f1_score": round(float(report_dict[cname]["f1-score"]), 4),
            "support": int(report_dict[cname]["support"]),
        }
        for cname in class_names
    ]

    # Save model weights & class map
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "backbone": backbone,
            "image_size": DL_CFG.image_size,
        },
        DL_CFG.model_path,
    )
    save_json({"class_names": class_names, "backbone": backbone}, DL_CFG.class_map_path)

    # Save plots & metrics
    _plot_training_curves(history, FIGURES_DIR / "dl_training_curves.png")
    _plot_dl_confusion_matrix(
        y_true, y_pred, class_names, FIGURES_DIR / "dl_confusion_matrix.png"
    )
    _save_gradcam_samples_figure(
        model,
        test_samples,
        class_names,
        eval_tf,
        device,
        FIGURES_DIR / "dl_gradcam_samples.png",
    )

    summary: dict[str, Any] = {
        "dataset_source": dataset_source,
        "backbone": backbone,
        "num_classes": len(class_names),
        "class_names": class_names,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "epochs_trained": len(history["train_loss"]),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "history": history,
        "per_class_metrics": per_class_rows,
    }
    save_json(summary, DL_CFG.metrics_json_path)
    save_csv(pd.DataFrame(per_class_rows), DL_CFG.metrics_csv_path)
    logger.info(
        "Disease CNN saved to %s | Test Acc=%.4f, Macro-F1=%.4f",
        DL_CFG.model_path,
        test_acc,
        test_f1,
    )
    return summary


_CACHED_DL_BUNDLE: dict[str, Any] | None = None


def load_disease_cnn() -> dict[str, Any]:
    """Load persisted Disease CNN weights and metadata."""
    global _CACHED_DL_BUNDLE
    if _CACHED_DL_BUNDLE is None:
        if not DL_CFG.model_path.exists():
            train_and_evaluate_disease_cnn(allow_download=False)
        checkpoint = torch.load(DL_CFG.model_path, map_location="cpu", weights_only=False)
        class_names: list[str] = checkpoint["class_names"]
        backbone: str = checkpoint.get("backbone", DL_CFG.backbone)
        image_size: int = int(checkpoint.get("image_size", DL_CFG.image_size))
        model = build_disease_model(
            num_classes=len(class_names),
            backbone=backbone,
            pretrained=False,
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _, eval_tf = build_transforms(image_size)
        _CACHED_DL_BUNDLE = {
            "model": model,
            "class_names": class_names,
            "backbone": backbone,
            "eval_tf": eval_tf,
        }
    return _CACHED_DL_BUNDLE


def predict_disease(
    image_input: Path | str | Image.Image,
    with_gradcam: bool = True,
    top_k: int = 3,
) -> dict[str, Any]:
    """Predict leaf disease class, probabilities, and optional Grad-CAM overlay."""
    bundle = load_disease_cnn()
    model: nn.Module = bundle["model"]
    class_names: list[str] = bundle["class_names"]
    eval_tf: transforms.Compose = bundle["eval_tf"]

    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as im:
            pil_img = im.convert("RGB")
    else:
        pil_img = image_input.convert("RGB")

    tensor = eval_tf(pil_img).unsqueeze(0)
    overlay_img: Image.Image | None = None

    if with_gradcam:
        _, overlay_img, pred_idx, probs = generate_gradcam_overlay(model, tensor, pil_img)
    else:
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
            pred_idx = int(np.argmax(probs))

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_preds = [
        {
            "disease": class_names[i],
            "display_name": class_names[i].replace("___", " — ").replace("_", " "),
            "probability": round(float(probs[i]), 4),
        }
        for i in top_indices
    ]

    return {
        "predicted_class": class_names[pred_idx],
        "display_name": class_names[pred_idx].replace("___", " — ").replace("_", " "),
        "confidence": round(float(probs[pred_idx]), 4),
        "top_k": top_preds,
        "gradcam_image": overlay_img,
    }


if __name__ == "__main__":
    train_and_evaluate_disease_cnn(allow_download=True)

