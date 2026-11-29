"""Dataset PyTorch pour la segmentation de polypes (Kvasir-SEG et formats similaires).

Prétraitement :
  - lecture en RGB (OpenCV lit en BGR -> conversion explicite)
  - redimensionnement 352x352 (images : bilinéaire, masques : plus proche voisin)
  - normalisation ImageNet
  - masque binaire {0,1}, forme (1, H, W)
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_SIZE = 352
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "kvasir-seg"
DEFAULT_SPLITS = ROOT / "splits"


def get_transforms(train: bool, size: int = IMG_SIZE) -> A.Compose:
    resize = A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST)
    norm = A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if not train:
        return A.Compose([resize, norm])
    return A.Compose([
        resize,
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        norm,
    ])


class PolypDataset(Dataset):
    """Retourne (image float32 [3,H,W], masque float32 [1,H,W] dans {0,1})."""

    def __init__(self, split: str = "train", data_dir=DEFAULT_DATA, splits_dir=DEFAULT_SPLITS,
                 train_aug=None, size: int = IMG_SIZE):
        self.data_dir = Path(data_dir)
        split_file = Path(splits_dir) / f"{split}.txt"
        self.names = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
        train = (split == "train") if train_aug is None else train_aug
        self.tf = get_transforms(train, size)

    def __len__(self):
        return len(self.names)

    def _find_mask(self, name: str) -> Path:
        stem = Path(name).stem
        for ext in (Path(name).suffix, ".png", ".jpg", ".jpeg", ".tif"):
            p = self.data_dir / "masks" / f"{stem}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Masque introuvable pour {name}")

    def __getitem__(self, i):
        name = self.names[i]
        img = cv2.imread(str(self.data_dir / "images" / name), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(name)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB (piège classique)
        mask = cv2.imread(str(self._find_mask(name)), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)

        out = self.tf(image=img, mask=mask)
        x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()   # (3, H, W)
        y = torch.from_numpy(out["mask"]).float().unsqueeze(0)          # (1, H, W)
        return x, y


if __name__ == "__main__":
    # Test rapide : python -m src.dataset
    from torch.utils.data import DataLoader

    ds = PolypDataset("train")
    x, y = ds[0]
    print(f"{len(ds)} images | x {tuple(x.shape)} {x.dtype} | y {tuple(y.shape)} uniques={y.unique().tolist()}")
    xb, yb = next(iter(DataLoader(ds, batch_size=4, shuffle=True)))
    print("batch :", tuple(xb.shape), tuple(yb.shape))
