import os, random
from pathlib import Path

random.seed(42)
img_dir = Path("kvasir-seg/images")
all_imgs = sorted([f.name for f in img_dir.glob("*.jpg")])
random.shuffle(all_imgs)

n = len(all_imgs)
train = all_imgs[:int(0.7*n)]
val   = all_imgs[int(0.7*n):int(0.85*n)]
test  = all_imgs[int(0.85*n):]

with open("split.txt", "w") as f:
    for name in train: f.write(f"train/{name}\n")
    for name in val:   f.write(f"val/{name}\n")
    for name in test:  f.write(f"test/{name}\n")

print(f"train={len(train)} val={len(val)} test={len(test)}")