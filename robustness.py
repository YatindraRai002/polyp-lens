import torch
import numpy as np
import torchvision.transforms.functional as TF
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


def add_noise(x, std=0.1):
    return torch.clamp(x + torch.randn_like(x) * std, 0, 1)


def eval_with(loader, model, perturb=None):
    dices = []
    with torch.no_grad():
        for img, mask in loader:
            img, mask = img.to(device), mask.to(device)
            if perturb:
                img = perturb(img)
            pred = (torch.sigmoid(model(img)) > 0.5).float()
            inter = (pred * mask).sum().item()
            dices.append((2 * inter + 1e-6) /
                         (pred.sum().item() + mask.sum().item() + 1e-6))
    return float(np.mean(dices))


clean = eval_with(test_loader, model)
noisy = eval_with(test_loader, model, lambda x: add_noise(x, 0.1))
blur = eval_with(test_loader, model,
                 lambda x: TF.gaussian_blur(x, kernel_size=[5, 5], sigma=[2.0, 2.0]))

print(f"Clean:       {clean:.4f}")
print(f"Noise 0.1:   {noisy:.4f}  (drop {clean - noisy:.4f})")
print(f"Blur 5x5:    {blur:.4f}  (drop {clean - blur:.4f})")