import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from dataset import KvasirDataset, val_tf

device = "cuda" if torch.cuda.is_available() else "cpu"

test_ds = KvasirDataset("split.txt", "test",
                        "kvasir-seg/images", "kvasir-seg/masks", val_tf)
df = pd.read_csv("test_results.csv")

model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                 in_channels=3, classes=1, activation=None).to(device)
model.load_state_dict(torch.load("best_unet_resnet34.pth", map_location=device))
model.eval()

worst = df.nsmallest(8, "dice")
fig, axes = plt.subplots(len(worst), 3, figsize=(9, 3 * len(worst)))

for row, (_, r) in enumerate(worst.iterrows()):
    img, mask = test_ds[int(r["idx"])]
    with torch.no_grad():
        pred = (torch.sigmoid(model(img.unsqueeze(0).to(device))) > 0.5)
        pred = pred.float().cpu().squeeze().numpy()

    axes[row, 0].imshow(img.permute(1, 2, 0).cpu().numpy())
    axes[row, 0].set_title("Image")
    axes[row, 1].imshow(mask.squeeze().cpu().numpy(), cmap="gray")
    axes[row, 1].set_title("GT")
    axes[row, 2].imshow(pred, cmap="gray")
    axes[row, 2].set_title(f"Pred (Dice={r['dice']:.2f})")
    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.savefig("failure_gallery.png", dpi=150)
print("Saved failure_gallery.png")