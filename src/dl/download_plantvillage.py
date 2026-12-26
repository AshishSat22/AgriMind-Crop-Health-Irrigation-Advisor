"""PlantVillage dataset download helper with synthetic leaf fallback.

Usage:
    python -m src.dl.download_plantvillage

If Kaggle credentials are configured (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`),
this script downloads the PlantVillage dataset via `kagglehub`. Otherwise, or if offline, it
generates a reproducible synthetic 8-class leaf dataset with disease-specific visual lesions
so the full CNN + Grad-CAM training pipeline executes end to end.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.config import DL_CFG, ensure_directories
from src.utils import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# 8 representative PlantVillage classes with distinct visual pathology signatures
SYNTHETIC_DISEASE_CLASSES: dict[str, dict[str, object]] = {
    "Tomato___healthy": {"leaf_rgb": (42, 138, 52), "lesion": "none"},
    "Tomato___Early_blight": {"leaf_rgb": (62, 128, 48), "lesion": "concentric_brown_rings"},
    "Tomato___Late_blight": {"leaf_rgb": (54, 114, 46), "lesion": "dark_water_soaked"},
    "Tomato___Bacterial_spot": {"leaf_rgb": (52, 134, 52), "lesion": "small_black_specks"},
    "Potato___healthy": {"leaf_rgb": (48, 146, 58), "lesion": "none"},
    "Potato___Early_blight": {"leaf_rgb": (66, 124, 45), "lesion": "yellow_halo_spots"},
    "Corn_(maize)___healthy": {"leaf_rgb": (40, 142, 62), "lesion": "long_leaf"},
    "Corn_(maize)___Common_rust_": {"leaf_rgb": (58, 125, 50), "lesion": "orange_rust_pustules"},
}


def _draw_synthetic_leaf(
    lesion_type: str,
    leaf_rgb: tuple[int, int, int],
    image_size: int,
    rng: np.random.Generator,
) -> Image.Image:
    """Render a synthetic leaf image with class-specific disease patterns."""
    bg_color = tuple(int(c) for c in rng.integers(185, 225, size=3))
    img = Image.new("RGB", (image_size, image_size), bg_color)
    draw = ImageDraw.Draw(img)

    cx = image_size // 2 + int(rng.integers(-10, 11))
    cy = image_size // 2 + int(rng.integers(-10, 11))

    # Draw leaf blade
    if lesion_type == "long_leaf" or lesion_type == "orange_rust_pustules":
        rx, ry = int(image_size * 0.18), int(image_size * 0.42)
    else:
        rx, ry = int(image_size * 0.30), int(image_size * 0.38)

    jitter = rng.integers(-12, 13, size=3)
    blade_col = tuple(int(np.clip(c + j, 20, 235)) for c, j in zip(leaf_rgb, jitter))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=blade_col, outline=(28, 85, 32), width=2)

    # Central midrib vein and lateral veins
    vein_col = (
        min(255, blade_col[0] + 28),
        min(255, blade_col[1] + 28),
        min(255, blade_col[2] + 15),
    )
    draw.line([(cx, cy - ry + 6), (cx, cy + ry - 6)], fill=vein_col, width=2)
    for dy in (-ry // 2, 0, ry // 2):
        draw.line([(cx, cy + dy), (cx - rx + 8, cy + dy - 10)], fill=vein_col, width=1)
        draw.line([(cx, cy + dy), (cx + rx - 8, cy + dy - 10)], fill=vein_col, width=1)

    # Disease-specific lesion rendering inside leaf boundary
    num_spots = int(rng.integers(5, 11))
    if lesion_type == "concentric_brown_rings":
        for _ in range(num_spots):
            sx = cx + int(rng.integers(-rx + 12, max(-rx + 13, rx - 12)))
            sy = cy + int(rng.integers(-ry + 14, max(-ry + 15, ry - 14)))
            r = int(rng.integers(6, 12))
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(112, 68, 32), outline=(65, 35, 18), width=2)
            draw.ellipse([sx - r // 2, sy - r // 2, sx + r // 2, sy + r // 2], fill=(82, 46, 20))
    elif lesion_type == "dark_water_soaked":
        for _ in range(int(rng.integers(3, 6))):
            sx = cx + int(rng.integers(-rx + 14, max(-rx + 15, rx - 14)))
            sy = cy + int(rng.integers(-ry + 16, max(-ry + 17, ry - 16)))
            rw = int(rng.integers(10, 18))
            rh = int(rng.integers(12, 22))
            draw.ellipse([sx - rw, sy - rh, sx + rw, sy + rh], fill=(38, 42, 34), outline=(95, 115, 70), width=2)
    elif lesion_type == "small_black_specks":
        for _ in range(int(rng.integers(18, 32))):
            sx = cx + int(rng.integers(-rx + 8, max(-rx + 9, rx - 8)))
            sy = cy + int(rng.integers(-ry + 10, max(-ry + 11, ry - 10)))
            r = int(rng.integers(2, 5))
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(22, 18, 16))
    elif lesion_type == "yellow_halo_spots":
        for _ in range(num_spots):
            sx = cx + int(rng.integers(-rx + 12, max(-rx + 13, rx - 12)))
            sy = cy + int(rng.integers(-ry + 14, max(-ry + 15, ry - 14)))
            r = int(rng.integers(6, 11))
            draw.ellipse([sx - r - 3, sy - r - 3, sx + r + 3, sy + r + 3], fill=(205, 195, 58))
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(95, 55, 25))
    elif lesion_type == "orange_rust_pustules":
        for _ in range(int(rng.integers(14, 24))):
            sx = cx + int(rng.integers(-rx + 6, max(-rx + 7, rx - 6)))
            sy = cy + int(rng.integers(-ry + 10, max(-ry + 11, ry - 10)))
            draw.rectangle([sx - 3, sy - 6, sx + 3, sy + 6], fill=(186, 86, 22))

    # Mild sensor noise & Gaussian blur for natural texture
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate_synthetic_plantvillage(
    dest_dir: Path = DL_CFG.dataset_dir,
    samples_per_class: int = DL_CFG.synthetic_samples_per_class,
    image_size: int = DL_CFG.image_size,
    seed: int = DL_CFG.random_state,
) -> Path:
    """Create a synthetic PlantVillage-style directory tree for offline reproducibility."""
    rng = np.random.default_rng(seed)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for class_name, spec in SYNTHETIC_DISEASE_CLASSES.items():
        class_dir = dest_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            img = _draw_synthetic_leaf(
                lesion_type=str(spec["lesion"]),
                leaf_rgb=spec["leaf_rgb"],  # type: ignore[arg-type]
                image_size=image_size,
                rng=rng,
            )
            img.save(class_dir / f"sample_{idx:03d}.png")

    logger.warning(
        "Generated synthetic fallback PlantVillage dataset (%d classes x %d images) at %s",
        len(SYNTHETIC_DISEASE_CLASSES),
        samples_per_class,
        dest_dir,
    )
    return dest_dir


def _has_class_folders(root: Path) -> bool:
    if not root.exists():
        return False
    class_dirs = [p for p in root.iterdir() if p.is_dir()]
    if len(class_dirs) < 2:
        return False
    return any(
        any(f.suffix.lower() in IMAGE_EXTENSIONS for f in cdir.iterdir() if f.is_file())
        for cdir in class_dirs
    )


def prepare_plantvillage_dataset(
    dest_dir: Path = DL_CFG.dataset_dir,
    allow_download: bool = True,
    max_classes: int = DL_CFG.max_classes,
    max_images_per_class: int = 120,
) -> tuple[Path, str]:
    """Locate, download, or synthesize a PlantVillage leaf disease directory."""
    if _has_class_folders(dest_dir):
        marker = dest_dir / ".source"
        source = marker.read_text(encoding="utf-8").strip() if marker.exists() else "local_dataset"
        return dest_dir, source

    if allow_download:
        try:
            import kagglehub

            raw_download = Path(kagglehub.dataset_download("emmarex/plantdisease"))
            candidate_root = raw_download / "PlantVillage"
            if not candidate_root.exists():
                candidate_root = raw_download

            class_dirs = sorted(
                [p for p in candidate_root.iterdir() if p.is_dir()],
                key=lambda p: p.name,
            )[:max_classes]

            if len(class_dirs) >= 2:
                dest_dir.mkdir(parents=True, exist_ok=True)
                for cdir in class_dirs:
                    target_cdir = dest_dir / cdir.name
                    target_cdir.mkdir(parents=True, exist_ok=True)
                    imgs = [
                        f
                        for f in sorted(cdir.iterdir())
                        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                    ][:max_images_per_class]
                    for img_path in imgs:
                        shutil.copy2(img_path, target_cdir / img_path.name)

                (dest_dir / ".source").write_text("kaggle_plantvillage_subset", encoding="utf-8")
                logger.info(
                    "Prepared PlantVillage subset (%d classes) at %s", len(class_dirs), dest_dir
                )
                return dest_dir, "kaggle_plantvillage_subset"
        except Exception as exc:
            logger.warning(
                "PlantVillage download unavailable (%s). Using synthetic leaf fallback.", exc
            )

    generate_synthetic_plantvillage(dest_dir=dest_dir)
    (dest_dir / ".source").write_text("synthetic_fallback", encoding="utf-8")
    return dest_dir, "synthetic_fallback"


if __name__ == "__main__":
    ensure_directories()
    path, src = prepare_plantvillage_dataset(allow_download=True)
    print(f"PlantVillage ready at {path} (source={src})")

