"""Grad-CAM explainability module for PyTorch CNN leaf disease models."""

from __future__ import annotations

from typing import Optional

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN classifiers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self.activations = out.detach()

        def backward_hook(
            _module: nn.Module,
            _grad_in: tuple[torch.Tensor | None, ...],
            grad_out: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_out and grad_out[0] is not None:
                self.gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        """Detach forward and backward hooks to avoid memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def compute_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single (1, C, H, W) tensor."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pool gradients over spatial dimensions -> channel weights
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        heatmap = cam.squeeze().cpu().numpy()
        max_val = float(np.max(heatmap))
        if max_val > 1e-8:
            heatmap = (heatmap - float(np.min(heatmap))) / (max_val - float(np.min(heatmap)) + 1e-8)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        return heatmap.astype(np.float32), target_class, probs.detach().cpu()


def resolve_target_layer(model: nn.Module) -> nn.Module:
    """Locate the final convolutional feature layer for MobileNetV2 or EfficientNet-B0."""
    if hasattr(model, "features"):
        return model.features[-1]
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            return module
    raise ValueError("Could not locate a convolutional layer for Grad-CAM.")


def overlay_heatmap_on_image(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Blend a [0, 1] heatmap onto a PIL RGB image without requiring OpenCV."""
    rgb_img = original_image.convert("RGB")
    h_map_img = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        rgb_img.size, Image.Resampling.BILINEAR
    )
    norm_map = np.asarray(h_map_img, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps[colormap_name]
    colored_map = (cmap(norm_map)[..., :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(rgb_img, dtype=np.float32)

    blended = (1.0 - alpha) * base_arr + alpha * colored_map
    blended = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


def generate_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: Optional[int] = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, Image.Image, int, np.ndarray]:
    """Run Grad-CAM on a preprocessed (1, C, H, W) tensor and return heatmap + overlay."""
    target_layer = resolve_target_layer(model)
    cam = GradCAM(model=model, target_layer=target_layer)
    try:
        heatmap, pred_idx, probs = cam.compute_heatmap(input_tensor, target_class=target_class)
    finally:
        cam.remove_hooks()

    overlay = overlay_heatmap_on_image(original_image, heatmap, alpha=alpha)
    return heatmap, overlay, pred_idx, probs.squeeze(0).numpy()
