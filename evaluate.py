import torch
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from dataset import KvasirDataset, val_tf

device = "cuda" if torch.cuda.is_available() else "cpu"

test_ds = KvasirDataset("split.txt", "test",
                        "kvasir-seg/images", "kvasir-seg/masks", val_tf)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                 in_channels=3, classes=1, activation=None).to(device)
model.load_state_dict(torch.load("best_unet_resnet34.pth", map_location=device))
model.eval()

records = []
with torch.no_grad():
    for i, (img, mask) in enumerate(test_loader):
        img, mask = img.to(device), mask.to(device)
        logits = model(img)
        pred = (torch.sigmoid(logits) > 0.5).float()

        inter = (pred * mask).sum().item()
        dice = (2 * inter + 1e-6) / (pred.sum().item() + mask.sum().item() + 1e-6)
        iou = (inter + 1e-6) / (pred.sum().item() + mask.sum().item() - inter + 1e-6)
        records.append({
            "idx": i,
            "dice": dice,
            "iou": iou,
            "target_pixels": mask.sum().item(),
            "pred_pixels": pred.sum().item(),
        })

df = pd.DataFrame(records)
df["size_bin"] = pd.qcut(df["target_pixels"], q=3,
                         labels=["small", "medium", "large"])

print("=== Overall ===")
print(f"Dice: {df.dice.mean():.4f} ± {df.dice.std():.4f}")
print(f"IoU:  {df.iou.mean():.4f} ± {df.iou.std():.4f}")

print("\n=== By target size ===")
print(df.groupby("size_bin", observed=True)[["dice", "iou"]]
        .agg(["mean", "std", "count"]))

df.to_csv("test_results.csv", index=False)
print("\nSaved test_results.csv")