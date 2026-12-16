import torch
import torch.nn as nn
import numpy as np
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import KvasirDataset, train_tf, val_tf


class DiceBCELoss(nn.Module):
    def __init__(self, weight_dice=0.5):
        super().__init__()
        self.weight_dice = weight_dice
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum()
        dice_loss = 1 - (2 * inter + 1e-6) / (probs.sum() + targets.sum() + 1e-6)
        return self.weight_dice * dice_loss + (1 - self.weight_dice) * bce_loss


def dice_score(logits, targets, thr=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs > thr).float()
    inter = (pred * targets).sum()
    return (2 * inter + 1e-6) / (pred.sum() + targets.sum() + 1e-6)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_ds = KvasirDataset("split.txt", "train",
                             "kvasir-seg/images", "kvasir-seg/masks", train_tf)
    val_ds = KvasirDataset("split.txt", "val",
                           "kvasir-seg/images", "kvasir-seg/masks", val_tf)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = DiceBCELoss(weight_dice=0.5)

    best_dice = 0
    for epoch in range(30):
        model.train()
        for img, mask in tqdm(train_loader, desc=f"Epoch {epoch}"):
            img, mask = img.to(device), mask.to(device)
            logits = model(img)
            loss = criterion(logits, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        dices = []
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                dices.append(dice_score(model(img), mask).item())
        val_dice = float(np.mean(dices))
        print(f"Epoch {epoch} val Dice: {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), "best_unet_resnet34.pth")
            print(f"  saved (best {best_dice:.4f})")

    print("Training done. Best val Dice:", best_dice)


if __name__ == "__main__":
    main()