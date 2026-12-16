import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class KvasirDataset(Dataset):
    def __init__(self, split_file, split_name, img_dir, mask_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.items = []

        # Build a stem -> mask path lookup (works for any mask extension/folder depth)
        self.mask_lookup = {}
        for f in self.mask_dir.rglob("*"):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                self.mask_lookup[f.stem] = f

        with open(split_file) as f:
            for line in f:
                split, name = line.strip().split("/")
                if split == split_name:
                    self.items.append(name)

        # Fail loudly if masks are missing
        missing = [n for n in self.items if Path(n).stem not in self.mask_lookup]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} masks missing for split '{split_name}', "
                f"e.g. {missing[:3]}. Mask dir contents sample: "
                f"{list(self.mask_dir.iterdir())[:5]}"
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name = self.items[idx]
        img_path = self.img_dir / name
        mask_path = self.mask_lookup[Path(name).stem]

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Could not read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Could not read mask: {mask_path}")
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        return img, mask.unsqueeze(0)


train_tf = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

val_tf = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])