"""Download MNIST, synthesize blank/printed tiles, and assemble leak-free datasets."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .augmentations import augment_tile
from .fonts import discover_digit_fonts, split_font_families

# Reliable mirrors for the original MNIST IDX files.
MNIST_MIRRORS: tuple[str, ...] = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)

MNIST_FILES: dict[str, str] = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

DOMAIN_MNIST = 0
DOMAIN_BLANK = 1
DOMAIN_PRINTED = 2
DOMAIN_NAMES = {0: "mnist", 1: "blank", 2: "printed"}


def _parse_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, num, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image magic number {magic} in {path}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(num, rows, cols)


def _parse_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, num = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label magic number {magic} in {path}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if len(data) != num:
        raise ValueError(f"Expected {num} labels, got {len(data)}")
    return data


def download_mnist(raw_dir: Path) -> dict[str, np.ndarray]:
    """Ensure official MNIST IDX archives exist locally and return parsed arrays."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in MNIST_FILES.values():
        dest = raw_dir / filename
        if dest.is_file() and dest.stat().st_size > 10_000:
            continue
        last_err: Exception | None = None
        for mirror in MNIST_MIRRORS:
            url = mirror + filename
            try:
                urllib.request.urlretrieve(url, dest)
                break
            except Exception as exc:  # pragma: no cover - network dependent
                last_err = exc
                if dest.exists():
                    dest.unlink()
        if not dest.is_file():
            raise RuntimeError(f"Failed to download {filename} from MNIST mirrors: {last_err}")

    return {
        "train_images": _parse_idx_images(raw_dir / MNIST_FILES["train_images"]),
        "train_labels": _parse_idx_labels(raw_dir / MNIST_FILES["train_labels"]),
        "test_images": _parse_idx_images(raw_dir / MNIST_FILES["test_images"]),
        "test_labels": _parse_idx_labels(raw_dir / MNIST_FILES["test_labels"]),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_blank_tiles(
    count: int,
    rng: np.random.Generator,
    image_size: int = 28,
    realistic: bool = True,
) -> np.ndarray:
    """Synthesize empty 8-puzzle tile class (label 0)."""
    tiles = np.zeros((count, image_size, image_size), dtype=np.uint8)
    for i in range(count):
        if not realistic:
            base = int(rng.integers(0, 12))
            tile = np.full((image_size, image_size), base, dtype=np.uint8)
            tiles[i] = tile
            continue

        mode = rng.random()
        if mode < 0.45:
            # Dark or off-black flat background
            bg = float(rng.uniform(0.0, 55.0))
        elif mode < 0.85:
            # Light paper / white tile background
            bg = float(rng.uniform(185.0, 255.0))
        else:
            # Mid-gray wooden / matte tile background
            bg = float(rng.uniform(60.0, 185.0))

        tile_f = np.full((image_size, image_size), bg, dtype=np.float32)
        if rng.random() < 0.7:
            noise_sigma = float(rng.uniform(0.5, 9.0))
            tile_f += rng.normal(0.0, noise_sigma, size=tile_f.shape)
        if rng.random() < 0.35:
            # Subtle dust speck / tiny scratch
            for _ in range(int(rng.integers(1, 4))):
                y = int(rng.integers(2, image_size - 2))
                x = int(rng.integers(2, image_size - 2))
                tile_f[y, x] = float(rng.uniform(0, 255))

        tile_u8 = np.clip(tile_f, 0, 255).astype(np.uint8)
        if rng.random() < 0.65:
            tile_u8 = augment_tile(tile_u8, rng, is_blank=True, allow_invert=False)
        tiles[i] = tile_u8
    return tiles


def render_printed_digit(
    digit: int,
    font_path: Path | None,
    rng: np.random.Generator,
    image_size: int = 28,
) -> np.ndarray:
    """Render a single printed digit centered in a 28x28 bright-on-dark canvas."""
    canvas_size = 48
    img = Image.new("L", (canvas_size, canvas_size), 0)
    draw = ImageDraw.Draw(img)

    font_size = int(rng.integers(24, 38))
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    if font_path is not None:
        try:
            font = ImageFont.truetype(str(font_path), size=font_size)
        except Exception:
            font = ImageFont.load_default(size=font_size)
    else:
        font = ImageFont.load_default(size=font_size)

    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    jitter_x = int(rng.integers(-3, 4))
    jitter_y = int(rng.integers(-3, 4))
    draw.text(
        (canvas_size // 2 - tw // 2 - bbox[0] + jitter_x, canvas_size // 2 - th // 2 - bbox[1] + jitter_y),
        text,
        fill=int(rng.integers(210, 256)),
        font=font,
    )
    resized = img.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def generate_printed_tiles(
    fonts: list[Path],
    per_class: int,
    rng: np.random.Generator,
    image_size: int = 28,
    augment: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate printed-font tiles for digits 1..8 across `fonts`."""
    total = per_class * 8
    images = np.zeros((total, image_size, image_size), dtype=np.uint8)
    labels = np.zeros((total,), dtype=np.uint8)
    idx = 0
    for digit in range(1, 9):
        for _ in range(per_class):
            fp = fonts[int(rng.integers(0, len(fonts)))] if fonts else None
            tile = render_printed_digit(digit, fp, rng, image_size=image_size)
            if augment:
                tile = augment_tile(tile, rng, is_blank=False, allow_invert=True)
            images[idx] = tile
            labels[idx] = digit
            idx += 1
    return images, labels


def _sample_mnist_digits(
    images: np.ndarray,
    labels: np.ndarray,
    max_per_class: int,
    rng: np.random.Generator,
    augment_prob: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Select digits 1..8 from MNIST arrays with balanced per-class caps."""
    out_imgs: list[np.ndarray] = []
    out_labels: list[int] = []
    for digit in range(1, 9):
        idxs = np.where(labels == digit)[0]
        if max_per_class > 0 and len(idxs) > max_per_class:
            idxs = rng.choice(idxs, size=max_per_class, replace=False)
        for i in idxs:
            tile = images[i]
            if augment_prob > 0 and rng.random() < augment_prob:
                tile = augment_tile(tile, rng, is_blank=False, allow_invert=True)
            out_imgs.append(tile)
            out_labels.append(digit)
    return np.stack(out_imgs, axis=0).astype(np.uint8), np.array(out_labels, dtype=np.uint8)


def _shuffle_split(
    imgs: np.ndarray,
    lbls: np.ndarray,
    doms: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = rng.permutation(len(imgs))
    return imgs[perm], lbls[perm], doms[perm]


def _make_manifest(
    name: str,
    seed: int,
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    font_split: dict[str, list[Path]],
    npz_path: Path,
) -> dict[str, Any]:
    split_summary: dict[str, Any] = {}
    for split_name, (_, lbls, doms) in splits.items():
        class_counts = {str(c): int(np.sum(lbls == c)) for c in range(9)}
        domain_counts = {DOMAIN_NAMES[d]: int(np.sum(doms == d)) for d in sorted(DOMAIN_NAMES)}
        split_summary[split_name] = {
            "total": int(len(lbls)),
            "class_counts": class_counts,
            "domain_counts": domain_counts,
        }
    return {
        "name": name,
        "seed": seed,
        "num_classes": 9,
        "label_map": {"0": "blank", **{str(d): str(d) for d in range(1, 9)}},
        "npz_path": str(npz_path.as_posix()),
        "sha256": _sha256_file(npz_path) if npz_path.is_file() else "",
        "splits": split_summary,
        "fonts": {
            split: [p.name for p in paths] for split, paths in font_split.items()
        },
        "leakage_policy": (
            "Official MNIST train/test splits strictly separated; val split carved from "
            "official train indices only; synthetic font families disjoint across train/val/test."
        ),
    }


def build_all_datasets(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    seed: int = 42,
    val_ratio: float = 0.15,
    max_train_per_class: int = 4500,
    max_test_per_class: int = 800,
    printed_train_per_class: int = 2400,
    printed_val_per_class: int = 400,
    printed_test_per_class: int = 500,
    blank_train: int = 3500,
    blank_val: int = 600,
    blank_test: int = 800,
    augment_prob: float = 0.75,
    include_printed_zero: bool = False,
    mnist_data: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build both `multidomain` and `vanilla_mnist` ablation datasets with zero leakage."""
    rng = np.random.default_rng(seed)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    mnist = mnist_data if mnist_data is not None else download_mnist(raw_dir)
    tr_imgs, tr_lbls = mnist["train_images"], mnist["train_labels"]
    te_imgs, te_lbls = mnist["test_images"], mnist["test_labels"]

    # Carve validation strictly from official MNIST training split (digits 1..8 only).
    valid_train_idx = np.where((tr_lbls >= 1) & (tr_lbls <= 8))[0]
    rng.shuffle(valid_train_idx)
    n_val = int(len(valid_train_idx) * val_ratio)
    mnist_val_idx = valid_train_idx[:n_val]
    mnist_tr_idx = valid_train_idx[n_val:]

    # Font discovery and family-disjoint split.
    fonts = discover_digit_fonts(max_fonts=80)
    font_split = split_font_families(fonts, train_ratio=0.70, val_ratio=0.15, seed=seed)

    # --- Build Multi-Domain Dataset ---
    md_tr_m_img, md_tr_m_lbl = _sample_mnist_digits(
        tr_imgs[mnist_tr_idx], tr_lbls[mnist_tr_idx], max_train_per_class, rng, augment_prob
    )
    md_va_m_img, md_va_m_lbl = _sample_mnist_digits(
        tr_imgs[mnist_val_idx], tr_lbls[mnist_val_idx], max(1, max_train_per_class // 5), rng, 0.4
    )
    md_te_m_img, md_te_m_lbl = _sample_mnist_digits(
        te_imgs, te_lbls, max_test_per_class, rng, 0.0
    )

    md_tr_p_img, md_tr_p_lbl = generate_printed_tiles(
        font_split["train"], printed_train_per_class, rng, augment=True
    )
    md_va_p_img, md_va_p_lbl = generate_printed_tiles(
        font_split["val"], printed_val_per_class, rng, augment=True
    )
    md_te_p_img, md_te_p_lbl = generate_printed_tiles(
        font_split["test"], printed_test_per_class, rng, augment=True
    )

    md_tr_b = generate_blank_tiles(blank_train, rng, realistic=True)
    md_va_b = generate_blank_tiles(blank_val, rng, realistic=True)
    md_te_b = generate_blank_tiles(blank_test, rng, realistic=True)

    # Optional printed '0' samples for puzzles that render literal '0' instead of blank.
    def _maybe_zero_tiles(split_fonts: list[Path], count: int) -> tuple[np.ndarray, np.ndarray]:
        if not include_printed_zero or count <= 0:
            return np.zeros((0, 28, 28), dtype=np.uint8), np.zeros((0,), dtype=np.uint8)
        imgs = [
            augment_tile(
                render_printed_digit(0, split_fonts[int(rng.integers(0, len(split_fonts)))] if split_fonts else None, rng),
                rng,
                is_blank=False,
                allow_invert=True,
            )
            for _ in range(count)
        ]
        return np.stack(imgs, axis=0), np.zeros((count,), dtype=np.uint8)

    z_tr_i, z_tr_l = _maybe_zero_tiles(font_split["train"], blank_train // 6)
    z_va_i, z_va_l = _maybe_zero_tiles(font_split["val"], blank_val // 6)
    z_te_i, z_te_l = _maybe_zero_tiles(font_split["test"], blank_test // 6)

    md_splits = {
        "train": _shuffle_split(
            np.concatenate([md_tr_m_img, md_tr_p_img, md_tr_b, z_tr_i]),
            np.concatenate([md_tr_m_lbl, md_tr_p_lbl, np.zeros(len(md_tr_b), dtype=np.uint8), z_tr_l]),
            np.concatenate([
                np.full(len(md_tr_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(md_tr_p_lbl), DOMAIN_PRINTED, dtype=np.uint8),
                np.full(len(md_tr_b), DOMAIN_BLANK, dtype=np.uint8),
                np.full(len(z_tr_l), DOMAIN_PRINTED, dtype=np.uint8),
            ]),
            rng,
        ),
        "val": _shuffle_split(
            np.concatenate([md_va_m_img, md_va_p_img, md_va_b, z_va_i]),
            np.concatenate([md_va_m_lbl, md_va_p_lbl, np.zeros(len(md_va_b), dtype=np.uint8), z_va_l]),
            np.concatenate([
                np.full(len(md_va_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(md_va_p_lbl), DOMAIN_PRINTED, dtype=np.uint8),
                np.full(len(md_va_b), DOMAIN_BLANK, dtype=np.uint8),
                np.full(len(z_va_l), DOMAIN_PRINTED, dtype=np.uint8),
            ]),
            rng,
        ),
        "test": _shuffle_split(
            np.concatenate([md_te_m_img, md_te_p_img, md_te_b, z_te_i]),
            np.concatenate([md_te_m_lbl, md_te_p_lbl, np.zeros(len(md_te_b), dtype=np.uint8), z_te_l]),
            np.concatenate([
                np.full(len(md_te_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(md_te_p_lbl), DOMAIN_PRINTED, dtype=np.uint8),
                np.full(len(md_te_b), DOMAIN_BLANK, dtype=np.uint8),
                np.full(len(z_te_l), DOMAIN_PRINTED, dtype=np.uint8),
            ]),
            rng,
        ),
    }

    md_path = processed_dir / "multidomain_dataset.npz"
    np.savez_compressed(
        md_path,
        train_images=md_splits["train"][0],
        train_labels=md_splits["train"][1],
        train_domains=md_splits["train"][2],
        val_images=md_splits["val"][0],
        val_labels=md_splits["val"][1],
        val_domains=md_splits["val"][2],
        test_images=md_splits["test"][0],
        test_labels=md_splits["test"][1],
        test_domains=md_splits["test"][2],
    )
    md_manifest = _make_manifest("multidomain", seed, md_splits, font_split, md_path)
    (manifests_dir / "multidomain_manifest.json").write_text(
        json.dumps(md_manifest, indent=2), encoding="utf-8"
    )

    # --- Build Vanilla MNIST Baseline Dataset (for domain-shift ablation) ---
    vn_tr_m_img, vn_tr_m_lbl = _sample_mnist_digits(
        tr_imgs[mnist_tr_idx], tr_lbls[mnist_tr_idx], max_train_per_class, rng, 0.0
    )
    vn_va_m_img, vn_va_m_lbl = _sample_mnist_digits(
        tr_imgs[mnist_val_idx], tr_lbls[mnist_val_idx], max(1, max_train_per_class // 5), rng, 0.0
    )
    vn_te_m_img, vn_te_m_lbl = _sample_mnist_digits(
        te_imgs, te_lbls, max_test_per_class, rng, 0.0
    )
    vn_tr_b = generate_blank_tiles(blank_train, rng, realistic=False)
    vn_va_b = generate_blank_tiles(blank_val, rng, realistic=False)
    vn_te_b = generate_blank_tiles(blank_test, rng, realistic=False)

    vn_splits = {
        "train": _shuffle_split(
            np.concatenate([vn_tr_m_img, vn_tr_b]),
            np.concatenate([vn_tr_m_lbl, np.zeros(len(vn_tr_b), dtype=np.uint8)]),
            np.concatenate([
                np.full(len(vn_tr_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(vn_tr_b), DOMAIN_BLANK, dtype=np.uint8),
            ]),
            rng,
        ),
        "val": _shuffle_split(
            np.concatenate([vn_va_m_img, vn_va_b]),
            np.concatenate([vn_va_m_lbl, np.zeros(len(vn_va_b), dtype=np.uint8)]),
            np.concatenate([
                np.full(len(vn_va_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(vn_va_b), DOMAIN_BLANK, dtype=np.uint8),
            ]),
            rng,
        ),
        "test": _shuffle_split(
            np.concatenate([vn_te_m_img, vn_te_b]),
            np.concatenate([vn_te_m_lbl, np.zeros(len(vn_te_b), dtype=np.uint8)]),
            np.concatenate([
                np.full(len(vn_te_m_lbl), DOMAIN_MNIST, dtype=np.uint8),
                np.full(len(vn_te_b), DOMAIN_BLANK, dtype=np.uint8),
            ]),
            rng,
        ),
    }

    vn_path = processed_dir / "vanilla_mnist_dataset.npz"
    np.savez_compressed(
        vn_path,
        train_images=vn_splits["train"][0],
        train_labels=vn_splits["train"][1],
        train_domains=vn_splits["train"][2],
        val_images=vn_splits["val"][0],
        val_labels=vn_splits["val"][1],
        val_domains=vn_splits["val"][2],
        test_images=vn_splits["test"][0],
        test_labels=vn_splits["test"][1],
        test_domains=vn_splits["test"][2],
    )
    vn_manifest = _make_manifest("vanilla_mnist", seed, vn_splits, {"train": [], "val": [], "test": []}, vn_path)
    (manifests_dir / "vanilla_mnist_manifest.json").write_text(
        json.dumps(vn_manifest, indent=2), encoding="utf-8"
    )

    return {
        "multidomain": md_manifest,
        "vanilla_mnist": vn_manifest,
        "font_split": font_split,
        "mnist_val_idx_count": int(len(mnist_val_idx)),
    }


def generate_sample_collage(npz_path: Path, output_path: Path, seed: int = 42) -> Path:
    """Create a visual collage showing samples for every class (0..8) and domain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(npz_path)
    images = data["train_images"]
    labels = data["train_labels"]
    domains = data["train_domains"]

    rng = np.random.default_rng(seed)
    n_cols = 9
    n_rows = 6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 7.2))
    fig.patch.set_facecolor("#0f172a")
    for cls in range(9):
        idxs = np.where(labels == cls)[0]
        chosen: list[int] = (
            [int(v) for v in rng.choice(idxs, size=min(n_rows, len(idxs)), replace=False)]
            if len(idxs)
            else []
        )
        for r in range(n_rows):
            ax = axes[r, cls]
            ax.axis("off")
            if r < len(chosen):
                i = chosen[r]
                ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
                dom = DOMAIN_NAMES.get(int(domains[i]), "?")
                if r == 0:
                    title = "0 (blank)" if cls == 0 else f"Digit {cls}"
                    ax.set_title(title, color="#f8fafc", fontsize=9, pad=4)
                ax.text(
                    1, 26, dom[0].upper(), color="#38bdf8", fontsize=6,
                    bbox={"facecolor": "#0f172a", "alpha": 0.6, "pad": 1, "edgecolor": "none"},
                )
    plt.suptitle("Custom Multi-Domain Training Samples (M=MNIST, B=Blank, P=Printed)", color="#f8fafc", fontsize=11)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


class NPZTileDataset:
    """Lightweight PyTorch-compatible Dataset wrapping saved .npz tile archives."""

    def __init__(self, npz_path: Path, split: str = "train", domain_filter: int | None = None):
        import torch

        data = np.load(npz_path)
        imgs = data[f"{split}_images"]
        lbls = data[f"{split}_labels"]
        doms = data[f"{split}_domains"]
        if domain_filter is not None:
            mask = doms == domain_filter
            imgs, lbls, doms = imgs[mask], lbls[mask], doms[mask]
        self.images = imgs
        self.labels = lbls
        self.domains = doms
        self._torch = torch

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any]:
        img = self.images[idx].astype(np.float32) / 255.0
        tensor = self._torch.from_numpy(img).unsqueeze(0)
        label = int(self.labels[idx])
        domain = int(self.domains[idx])
        return tensor, label, domain
