"""Generate synthetic image sets for the transfer-learning solder demo.

Two datasets under data/ (48x48 grayscale PNGs):

  pretrain/   - 900 images, 3 classes (wafer_excess, wafer_normal, wafer_thin)
                from the factory's OLD product line: same visual elements
                (blob, arm, speckle) but strong signal and plenty of labels.
                Used ONLY to pretrain the CNN backbone (source task).
  solder/     - labeled target task with deliberately little data:
                train 40/class and test 30/class for 3 classes
                (good, bridging, insufficient) - 210 images total.

Seed 42.
"""

import numpy as np
from pathlib import Path
from PIL import Image

SEED = 42
SIZE = 48
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PRETRAIN_CLASSES = ["wafer_excess", "wafer_normal", "wafer_thin"]
SOLDER_CLASSES = ["good", "bridging", "insufficient"]


def _plate(rng):
    img = rng.normal(110, 8, (SIZE, SIZE))
    img += rng.normal(0, 6, (SIZE, SIZE)) * (
        np.linspace(0, 1, SIZE)[None, :] + np.linspace(0, 1, SIZE)[:, None])
    return img


def _pretrain_image(cls, rng):
    img = _plate(rng) * 0.7 + 40
    img += rng.normal(0, 10, (SIZE, SIZE))
    _clutter(img, rng)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    cx = SIZE // 2 + rng.normal(0, 3)
    cy = SIZE // 2 + rng.normal(0, 3)
    if cls == "wafer_normal":
        r = 9 + rng.normal(0, 1.0)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(60, 12)
        ring = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r + 3) ** 2) & ~disk
        img[ring] += rng.normal(28, 8)
    elif cls == "wafer_excess":
        r = 7 + rng.normal(0, 1.0)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(55, 12)
        side = rng.integers(0, 4)
        length = rng.integers(9, 15)
        x, y = int(cx), int(cy)
        step = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}[side]
        for t in range(length):
            x, y = x + step[0], y + step[1]
            if 0 <= x < SIZE and 0 <= y < SIZE:
                img[y, x] += rng.normal(50, 10)
                if rng.random() < 0.6:
                    img[min(SIZE - 1, y + (1 if step[1] else 1)),
                        min(SIZE - 1, x + (1 if step[0] else 1))] += 35
    else:
        r = 4 + rng.normal(0, 0.8)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(55, 12)
        for _ in range(25):
            x = int(np.clip(cx + rng.normal(0, 8), 0, SIZE - 1))
            y = int(np.clip(cy + rng.normal(0, 8), 0, SIZE - 1))
            img[y, x] += rng.normal(22, 10)
    img += rng.normal(0, 8, (SIZE, SIZE))
    return np.clip(img, 0, 255)


def _clutter(img, rng):
    for _ in range(rng.integers(1, 3)):
        x0 = rng.integers(2, SIZE - 2)
        y0 = rng.integers(2, SIZE - 2)
        dx, dy = rng.choice([-1, 0, 1]), rng.choice([-1, 0, 1])
        if dx == 0 and dy == 0:
            dx = 1
        for t in range(rng.integers(6, 14)):
            x, y = x0 + dx * t, y0 + dy * t
            if 0 <= x < SIZE and 0 <= y < SIZE:
                img[y, x] += rng.normal(28, 12)


def _solder_image(cls, rng):
    img = _plate(rng) * 0.6 + 45
    img += rng.normal(0, 12, (SIZE, SIZE))
    _clutter(img, rng)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    cx = SIZE // 2 + rng.normal(0, 3)
    cy = SIZE // 2 + rng.normal(0, 3)
    if cls == "good":
        r = 9 + rng.normal(0, 1.2)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(45, 14)
        ring = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r + 3) ** 2) & ~disk
        img[ring] += rng.normal(20, 10)
    elif cls == "bridging":
        r = 7 + rng.normal(0, 1.2)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(40, 14)
        side = rng.integers(0, 4)
        length = rng.integers(7, 12)
        x, y = int(cx), int(cy)
        step = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}[side]
        for t in range(length):
            x, y = x + step[0], y + step[1]
            if 0 <= x < SIZE and 0 <= y < SIZE and rng.random() < 0.75:
                img[y, x] += rng.normal(26, 12)
    else:
        r = 5 + rng.normal(0, 1.0)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        img[disk] += rng.normal(30, 14)
        for _ in range(22):
            x = int(np.clip(cx + rng.normal(0, 9), 0, SIZE - 1))
            y = int(np.clip(cy + rng.normal(0, 9), 0, SIZE - 1))
            img[y, x] += rng.normal(18, 10)
    img += rng.normal(0, 8, (SIZE, SIZE))
    return np.clip(img, 0, 255)


def _write_set(root, classes, per_class, fn, rng):
    for cls in classes:
        folder = root / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = fn(cls, rng)
            Image.fromarray(img.astype(np.uint8), mode="L").save(
                folder / f"{cls}_{i:03d}.png")


def generate_dataset():
    rng = np.random.default_rng(SEED)
    pretrain_dir = DATA_DIR / "pretrain"
    solder_dir = DATA_DIR / "solder"
    if pretrain_dir.exists():
        import shutil; shutil.rmtree(pretrain_dir)
    if solder_dir.exists():
        import shutil; shutil.rmtree(solder_dir)
    _write_set(pretrain_dir, PRETRAIN_CLASSES, 300, _pretrain_image, rng)
    _write_set(solder_dir / "train", SOLDER_CLASSES, 40, _solder_image, rng)
    _write_set(solder_dir / "test", SOLDER_CLASSES, 30, _solder_image, rng)


if __name__ == "__main__":
    generate_dataset()
    pre = sum((DATA_DIR / "pretrain" / c).exists() for c in PRETRAIN_CLASSES)
    tr = sum((DATA_DIR / "solder" / "train" / c).exists() for c in SOLDER_CLASSES)
    te = sum((DATA_DIR / "solder" / "test" / c).exists() for c in SOLDER_CLASSES)
    print(f"wrote pretrain/ ({pre} classes x 300) and solder/ "
          f"(train {tr} classes x 40, test {te} classes x 30)")
