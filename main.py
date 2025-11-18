"""
Image Corruption Classifier
Run:
    # Train
    python main.py --mode train --epochs 20 --batch 128

    # Evaluate / test
    python main.py --mode eval --checkpoint checkpoint.pth

    # Inference example on a single image (will download a CIFAR sample)
    python main.py --mode infer --checkpoint checkpoint.pth
"""

import argparse
import math
import os
import random
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CORRUPTION_TYPES = ["clean", "gaussian_noise", "salt_pepper", "blur", "jpeg"]

# --- Utilities to corrupt images (PIL / Tensor aware) ---
def add_gaussian_noise(img: torch.Tensor, std: float = 0.1) -> torch.Tensor:
    """img: [C,H,W] in [0,1]"""
    noise = torch.randn_like(img) * std
    out = img + noise
    return torch.clamp(out, 0.0, 1.0)

def add_salt_and_pepper(img: torch.Tensor, amount: float = 0.05) -> torch.Tensor:
    out = img.clone()
    c, h, w = out.shape
    num_pixels = int(amount * h * w)
    for _ in range(num_pixels):
        y = random.randrange(h)
        x = random.randrange(w)
        val = 1.0 if random.random() < 0.5 else 0.0
        out[:, y, x] = val
    return out

def add_blur(img: torch.Tensor, radius: int = 1) -> torch.Tensor:
    # Implement simple box blur via convolution
    c, h, w = img.shape
    kernel_size = 2*radius+1
    kernel = torch.ones((1,1,kernel_size,kernel_size), device=img.device) / (kernel_size**2)
    img_batch = img.unsqueeze(0)  # [1,C,H,W]
    blurred = F.conv2d(img_batch, kernel.expand(img.shape[0],1,kernel_size,kernel_size), padding=radius, groups=img.shape[0])
    return blurred.squeeze(0)

def add_jpeg_artifact(img: torch.Tensor, quality: int = 30) -> torch.Tensor:
    # Pillow-based JPEG simulation requires PIL; we'll use torchvision's encode_jpeg if available,
    # but to keep dependencies minimal, approximate by quantizing in YUV-ish space.
    # Simple quantization on RGB channels:
    levels = max(2, int(quality/10))  # coarse quantization
    out = torch.round(img * (levels-1)) / (levels-1)
    return torch.clamp(out, 0.0, 1.0)

def apply_corruption(img: torch.Tensor, corruption: str) -> torch.Tensor:
    if corruption == "clean":
        return img
    elif corruption == "gaussian_noise":
        return add_gaussian_noise(img, std=0.12)
    elif corruption == "salt_pepper":
        return add_salt_and_pepper(img, amount=0.06)
    elif corruption == "blur":
        return add_blur(img, radius=1)
    elif corruption == "jpeg":
        return add_jpeg_artifact(img, quality=25)
    else:
        raise ValueError(corruption)

# --- Dataset that yields (corrupted_image, label) ---
class CorruptedCIFAR10(Dataset):
    def __init__(self, root: str = "./data", train: bool = True, transform=None, corruption_types: List[str] = CORRUPTION_TYPES):
        self.cifar = datasets.CIFAR10(root=root, train=train, download=True)
        self.transform = transform
        self.corruption_types = corruption_types

    def __len__(self):
        return len(self.cifar) * len(self.corruption_types)  # each image used with every corruption (balanced)

    def __getitem__(self, idx):
        # Map large index to base image index and corruption index
        base_idx = idx % len(self.cifar)
        corr_idx = idx // len(self.cifar)
        image, _ = self.cifar[base_idx]  # PIL Image

        if self.transform is not None:
            img_t = self.transform(image)  # Tensor [C,H,W], 0..1
        else:
            img_t = TF.to_tensor(image)

        corruption = self.corruption_types[corr_idx % len(self.corruption_types)]
        corrupted = apply_corruption(img_t, corruption)
        label = self.corruption_types.index(corruption)
        return corrupted, label

# --- Simple CNN model ---
class SimpleCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(128*4*4, 256)
        self.fc2 = nn.Linear(256, n_classes)
        self.dropout = nn.Dropout(0.35)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x)); x = self.pool(x)
        x = F.relu(self.conv2(x)); x = self.pool(x)
        x = F.relu(self.conv3(x)); x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --- Training / evaluation utilities ---
def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc="Train batches", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits = model(imgs)
        loss = loss_fn(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return running_loss / total, correct / total

def evaluate(model, loader, loss_fn):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = model(imgs)
            loss = loss_fn(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    return running_loss / total, correct / total

# --- Helpers for visualization/inference ---
def show_image_tensor(img_t):
    img = img_t.cpu().numpy().transpose(1,2,0)
    plt.imshow(np.clip(img,0,1))
    plt.axis('off')
    plt.show()

def inference_demo(model, transform):
    # load a few base CIFAR images and show predictions on corrupted variants
    base_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=None)
    model.eval()
    with torch.no_grad():
        for i in range(5):
            pil_img, _ = base_ds[i]
            img_t = TF.to_tensor(pil_img).to(DEVICE)
            fig = plt.figure(figsize=(12,2))
            for j, corr in enumerate(CORRUPTION_TYPES):
                corrupted = apply_corruption(TF.to_tensor(pil_img), corr).unsqueeze(0).to(DEVICE)
                logits = model(corrupted)
                pred = CORRUPTION_TYPES[logits.argmax(dim=1).item()]
                ax = fig.add_subplot(1, len(CORRUPTION_TYPES), j+1)
                ax.imshow(np.clip(corrupted.squeeze(0).cpu().numpy().transpose(1,2,0),0,1))
                ax.set_title(f"{corr}\\n-> {pred}")
                ax.axis('off')
            plt.show()

# --- Main runner ---
def main(args):
    transform = transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),           # 0..1
    ])

    dataset = CorruptedCIFAR10(root="./data", train=True, transform=transform)
    n_total = len(dataset)
    # We'll keep a small validation split
    val_size = int(0.1 * n_total)
    train_size = n_total - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

    # small test dataset separate
    test_ds = CorruptedCIFAR10(root="./data", train=False, transform=transform)

    batch_size = args.batch
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = SimpleCNN(n_classes=len(CORRUPTION_TYPES)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    best_val_acc = 0.0
    if args.mode == "train":
        for epoch in range(start_epoch, args.epochs):
            print(f"Epoch {epoch+1}/{args.epochs}")
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn)
            val_loss, val_acc = evaluate(model, val_loader, loss_fn)
            print(f"  Train loss {train_loss:.4f} acc {train_acc:.4f}")
            print(f"  Val   loss {val_loss:.4f} acc {val_acc:.4f}")

            # save best
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                ckpt = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                }
                torch.save(ckpt, args.checkpoint)
                print(f"  Saved checkpoint to {args.checkpoint}")

        # final evaluation on test
        print("Loading best checkpoint for test eval...")
        ckpt = torch.load(args.checkpoint, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        test_loss, test_acc = evaluate(model, test_loader, loss_fn)
        print(f"Test loss {test_loss:.4f} acc {test_acc:.4f}")

    elif args.mode == "eval":
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError("Checkpoint not found: " + args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        test_loss, test_acc = evaluate(model, test_loader, loss_fn)
        print(f"Eval: test loss {test_loss:.4f} acc {test_acc:.4f}")

    elif args.mode == "infer":
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError("Checkpoint not found: " + args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        inference_demo(model, transform)

    else:
        raise ValueError("mode must be one of train/eval/infer")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train","eval","infer"], default="train")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pth")
    args = parser.parse_args()
    print("Device:", DEVICE)
    main(args)
