"""
Fine-tune an ImageNet-pretrained ResNet on hand crops and export it in the
format classifiers.py expects (TorchScript + labels file).

Prereq: hand crops produced by the project's own pipeline, so training crops
match what the live app feeds the model:
    python extract_landmarks.py --data path/to/asl_alphabet_train/asl_alphabet_train --save-crops crops

Usage:
    python train_cnn.py --crops crops                                  # ResNet-18
    python train_cnn.py --crops crops --arch resnet50 --epochs 5
    python train_cnn.py --crops crops --extra crops_jack --extra-repeat 20   # add our own webcam crops

Outputs:
    models/cnn_model.pt        TorchScript, input 1x3x224x224, output = raw logits
    models/cnn_labels.txt      class names in output order

pip install torch torchvision   (use a GPU machine / Colab; CPU works but is slow)
"""

import argparse
import os
import re
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

SIZE = 224
MEAN = [0.485, 0.456, 0.406]     # must match classifiers.py
STD = [0.229, 0.224, 0.225]
IMG_EXTS = (".jpg", ".jpeg", ".png")


def frame_number(fn):
    """'A1234.jpg' -> 1234. The Kaggle images are consecutive video frames, so
    neighbouring numbers are near-duplicates."""
    m = re.findall(r"\d+", fn)
    return int(m[-1]) if m else 0


def list_samples(root, classes):
    """{class_index: [paths sorted by frame number]}"""
    out = defaultdict(list)
    for ci, c in enumerate(classes):
        folder = os.path.join(root, c)
        files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)]
        files.sort(key=frame_number)
        out[ci] = [os.path.join(folder, f) for f in files]
    return out


def block_split(samples, val_frac=0.1, test_frac=0.1):
    """Split each class into contiguous blocks of frames (train | val | test).
    A random split would put near-identical neighbouring frames in both train
    and test and inflate accuracy."""
    train, val, test = [], [], []
    for ci, paths in samples.items():
        n = len(paths)
        n_test, n_val = int(n * test_frac), int(n * val_frac)
        n_train = n - n_val - n_test
        train += [(p, ci) for p in paths[:n_train]]
        val += [(p, ci) for p in paths[n_train:n_train + n_val]]
        test += [(p, ci) for p in paths[n_train + n_val:]]
    return train, val, test


class CropDataset(Dataset):
    def __init__(self, items, train):
        self.items = items
        aug = [
            # wide enough to cover differences in hand tilt, distance and crop
            # tightness between the Kaggle signer and a webcam user
            T.RandomAffine(degrees=25, translate=(0.15, 0.15), scale=(0.75, 1.25)),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        ] if train else []
        # NOTE: no horizontal flip. Flipping turns a right-hand sign into a
        # left-hand one, which is a different distribution than the app sees.
        self.tf = T.Compose(aug + [T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        bgr = cv2.imread(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # same resize call as CNNClassifier.preprocess in classifiers.py
        rgb = cv2.resize(rgb, (SIZE, SIZE))
        return self.tf(Image.fromarray(rgb)), label


def build_model(arch, num_classes):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    else:
        raise ValueError(arch)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True, help="folder of crops, one subfolder per class")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="crop folders from our own webcam recordings (added to TRAIN only). "
                         "Never pass the person you test on.")
    ap.add_argument("--extra-repeat", type=int, default=20,
                    help="repeat the extra data this many times per epoch (it's small)")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    classes = sorted(d for d in os.listdir(args.crops)
                     if os.path.isdir(os.path.join(args.crops, d)))
    print(f"{len(classes)} classes: {' '.join(classes)}")

    train_items, val_items, test_items = block_split(list_samples(args.crops, classes))

    train_sets = [CropDataset(train_items, train=True)]
    for extra in args.extra:
        ex_classes = [c for c in classes if os.path.isdir(os.path.join(extra, c))]
        ex_items = [(p, classes.index(c)) for c in ex_classes
                    for p in [os.path.join(extra, c, f)
                              for f in os.listdir(os.path.join(extra, c))
                              if f.lower().endswith(IMG_EXTS)]]
        print(f"{extra}: {len(ex_items)} extra training crops (x{args.extra_repeat})")
        train_sets += [CropDataset(ex_items, train=True)] * args.extra_repeat

    print(f"train {sum(len(s) for s in train_sets)}  val {len(val_items)}  test {len(test_items)}")

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=(device == "cuda"))
    train_loader = DataLoader(ConcatDataset(train_sets), shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(CropDataset(val_items, train=False), **kw)
    test_loader = DataLoader(CropDataset(test_items, train=False), **kw)

    model = build_model(args.arch, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=args.lr, total_steps=args.epochs * len(train_loader))
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{args.epochs}  loss {running / len(train_loader):.4f}  "
              f"val acc {val_acc:.2%}  ({time.time() - t0:.0f}s)")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"held-out block test accuracy: {evaluate(model, test_loader, device):.2%} "
          "(optimistic: same signer/backgrounds as training; use evaluate.py on webcam data)")

    # ---- export for the app ----
    os.makedirs(args.out, exist_ok=True)
    model = model.cpu().eval()
    example = torch.randn(1, 3, SIZE, SIZE)
    traced = torch.jit.trace(model, example)
    with torch.no_grad():
        assert torch.allclose(model(example), traced(example), atol=1e-4), "trace mismatch"
    pt_path = os.path.join(args.out, "cnn_model.pt")
    traced.save(pt_path)
    with open(os.path.join(args.out, "cnn_labels.txt"), "w") as f:
        f.write("\n".join(classes))
    print(f"Saved -> {pt_path} and cnn_labels.txt")


if __name__ == "__main__":
    main()