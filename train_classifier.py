"""Train a 4-class brain MRI tumor/disease classifier (glioma, meningioma, notumor, pituitary).
Combines deduplicated Dataset 1 + Dataset2 (with Dataset2/Testing held out) plus
tumor-bearing axial slices from the BraTS2020 training split only for 3D NIfTI generalization.
Run: python train_classifier.py"""
import argparse
import glob
import hashlib
import os
import random
from collections import Counter

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import EfficientNetBN
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
IMG_SIZE = 224


def preprocess_slice_uint8(arr2d, size=IMG_SIZE):
    """Normalize a 2D grayscale array to [0, 255] uint8 at target square resolution."""
    arr = np.asarray(arr2d, dtype=np.float32)
    lo, hi = np.percentile(arr, (1, 99.5))
    norm = np.clip((arr - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    im = Image.fromarray((norm * 255.0).round().astype(np.uint8), mode="L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def batch_to_imagenet(batch_u8, device):
    """Convert (B, H, W) uint8 tensor on device to normalized (B, 3, H, W) float32."""
    x = batch_u8.to(device=device, dtype=torch.float32).div_(255.0)
    x = x.unsqueeze(1).repeat(1, 3, 1, 1)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (x - mean) / std


def collect_2d_items(ds1_dir, ds2_dir):
    """Collect MD5-deduplicated 2D MRI samples, keeping Dataset2/Testing strictly held out."""
    sources = [
        (ds2_dir, "Testing", "test"),
        (ds2_dir, "Training", "pool"),
        (ds1_dir, "Train", "pool"),
        (ds1_dir, "Test", "pool"),
    ]
    seen_cls = {}
    test_items = []
    pool_items = []
    seen_hashes = set()

    for root, sub, bucket in sources:
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for cls in CLASSES:
            cdir = os.path.join(base, cls)
            if not os.path.isdir(cdir):
                continue
            for fname in sorted(os.listdir(cdir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                path = os.path.join(cdir, fname)
                with open(path, "rb") as fp:
                    digest = hashlib.md5(fp.read()).hexdigest()
                if digest in seen_cls and seen_cls[digest] != cls:
                    continue
                seen_cls[digest] = cls
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                label_idx = CLASSES.index(cls)
                if bucket == "test":
                    test_items.append((path, label_idx))
                else:
                    pool_items.append((path, label_idx))
    return pool_items, test_items


def collect_brats_train_slices(data_dir, slices_per_vol=2):
    """Extract tumor-bearing axial slices strictly from the train split of train.py."""
    ids = sorted(os.path.basename(p) for p in glob.glob(os.path.join(data_dir, "imagesTr", "BRATS*.nii.gz")))
    if not ids:
        return [], []
    random.Random(42).shuffle(ids)
    n = len(ids)
    train_ids = ids[:int(0.7 * n)]
    test_ids = ids[int(0.85 * n):]

    glioma_idx = CLASSES.index("glioma")
    samples = []
    for name in tqdm(train_ids, desc="Sampling BraTS train slices"):
        vol = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "imagesTr", name))).get_fdata(dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        lab = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "labelsTr", name))).get_fdata() > 0
        areas = lab.sum(axis=(0, 1))
        valid_z = np.where(areas >= 100)[0]
        if len(valid_z) == 0:
            continue
        picks = np.linspace(0, len(valid_z) - 1, min(slices_per_vol, len(valid_z)), dtype=int)
        for z in valid_z[picks]:
            # Rotate 90 deg CCW so anterior points up, matching backend PNG orientation & axial JPGs.
            sl = np.rot90(vol[:, :, int(z)]).copy()
            samples.append((preprocess_slice_uint8(sl), glioma_idx))
    return samples, test_ids


class CachedSliceDataset(Dataset):
    def __init__(self, arrays, labels, augment=False):
        self.arrays = arrays
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.arrays)

    def __getitem__(self, idx):
        arr = self.arrays[idx]
        if self.augment:
            if random.random() < 0.5:
                arr = np.fliplr(arr).copy()
            # Mild scale/brightness jitter for scanner contrast variation.
            if random.random() < 0.5:
                gain = random.uniform(0.85, 1.15)
                bias = random.uniform(-12.0, 12.0)
                arr = np.clip(arr.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        return torch.from_numpy(np.array(arr, copy=True)), self.labels[idx]


def load_2d_cache(items, desc):
    arrays, labels = [], []
    for path, lbl in tqdm(items, desc=desc):
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L"), dtype=np.float32)
        arrays.append(preprocess_slice_uint8(arr))
        labels.append(lbl)
    return arrays, labels


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    per_cls_ok = Counter()
    per_cls_tot = Counter()
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(batch_to_imagenet(xb, device))
            preds = logits.argmax(dim=1).cpu()
            correct += int((preds == yb).sum())
            total += len(yb)
            for p, y in zip(preds.tolist(), yb.tolist()):
                per_cls_tot[y] += 1
                if p == y:
                    per_cls_ok[y] += 1
    acc = correct / max(total, 1)
    details = {CLASSES[i]: round(per_cls_ok[i] / max(per_cls_tot[i], 1), 3) for i in range(len(CLASSES))}
    return acc, details


def evaluate_brats_volumes(model, data_dir, test_ids, device):
    """Evaluate volume-level glioma accuracy on unseen BraTS 3D test volumes."""
    model.eval()
    glioma_idx = CLASSES.index("glioma")
    ok = 0
    with torch.no_grad():
        for name in tqdm(test_ids, desc="Testing BraTS 3D"):
            vol = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "imagesTr", name))).get_fdata(dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]
            lab = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "labelsTr", name))).get_fdata() > 0
            areas = lab.sum(axis=(0, 1))
            valid_z = np.where(areas >= 50)[0]
            if len(valid_z) == 0:
                valid_z = np.arange(vol.shape[2] // 4, 3 * vol.shape[2] // 4)
            picks = np.linspace(0, len(valid_z) - 1, min(7, len(valid_z)), dtype=int)
            batch = torch.stack([
                torch.from_numpy(preprocess_slice_uint8(np.rot90(vol[:, :, int(z)]).copy()))
                for z in valid_z[picks]
            ])
            probs = F.softmax(model(batch_to_imagenet(batch, device)), dim=1).mean(dim=0)
            if int(probs.argmax().item()) == glioma_idx:
                ok += 1
    return ok / max(len(test_ids), 1)


def main():
    parser = argparse.ArgumentParser(description="Train 4-class MRI tumor classifier.")
    parser.add_argument("--ds1", default="Dataset 1")
    parser.add_argument("--ds2", default="Dataset2")
    parser.add_argument("--brats-dir", default=os.path.join("data", "Task01_BrainTumour"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", default="tumor_cls.pt")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.eval_only:
        _, test_items = collect_2d_items(args.ds1, args.ds2)
        test_arr, test_lbl = load_2d_cache(test_items, "Caching 2D test")
        brats_ids = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.brats_dir, "imagesTr", "BRATS*.nii.gz")))
        random.Random(42).shuffle(brats_ids)
        brats_test_ids = brats_ids[int(0.85 * len(brats_ids)):] if brats_ids else []
        model = EfficientNetBN("efficientnet-b0", spatial_dims=2, in_channels=3, num_classes=len(CLASSES), pretrained=False).to(device)
        model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
        test_loader = DataLoader(CachedSliceDataset(test_arr, test_lbl, augment=False), batch_size=args.batch_size)
        test_acc, test_details = evaluate(model, test_loader, device)
        print(f"TEST 2D accuracy (Dataset2/Testing, {len(test_arr)} imgs): {test_acc:.4f} {test_details}", flush=True)
        if brats_test_ids:
            b_acc = evaluate_brats_volumes(model, args.brats_dir, brats_test_ids, device)
            print(f"TEST 3D BraTS unseen glioma accuracy ({len(brats_test_ids)} vols): {b_acc:.4f}", flush=True)
        return

    pool_items, test_items = collect_2d_items(args.ds1, args.ds2)
    rng = random.Random(42)
    by_cls = {i: [] for i in range(len(CLASSES))}
    for item in pool_items:
        by_cls[item[1]].append(item)
    train_items, val_items = [], []
    for i in range(len(CLASSES)):
        rng.shuffle(by_cls[i])
        cut = int(0.9 * len(by_cls[i]))
        train_items.extend(by_cls[i][:cut])
        val_items.extend(by_cls[i][cut:])

    train_arr, train_lbl = load_2d_cache(train_items, "Caching 2D train")
    val_arr, val_lbl = load_2d_cache(val_items, "Caching 2D val")
    test_arr, test_lbl = load_2d_cache(test_items, "Caching 2D test")

    brats_samples, brats_test_ids = collect_brats_train_slices(args.brats_dir, slices_per_vol=2)
    if brats_samples:
        rng.shuffle(brats_samples)
        b_cut = int(0.9 * len(brats_samples))
        for arr, lbl in brats_samples[:b_cut]:
            train_arr.append(arr)
            train_lbl.append(lbl)
        for arr, lbl in brats_samples[b_cut:]:
            val_arr.append(arr)
            val_lbl.append(lbl)

    print(f"Samples -> train={len(train_arr)}, val={len(val_arr)}, test2d={len(test_arr)}, brats_test3d={len(brats_test_ids)}", flush=True)

    counts = Counter(train_lbl)
    weights = torch.tensor([len(train_lbl) / (len(CLASSES) * counts[i]) for i in range(len(CLASSES))], dtype=torch.float32)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training EfficientNet-B0 on device={device} for {args.epochs} epochs", flush=True)

    train_loader = DataLoader(CachedSliceDataset(train_arr, train_lbl, augment=True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(CachedSliceDataset(val_arr, val_lbl, augment=False), batch_size=args.batch_size)
    test_loader = DataLoader(CachedSliceDataset(test_arr, test_lbl, augment=False), batch_size=args.batch_size)

    model = EfficientNetBN("efficientnet-b0", spatial_dims=2, in_channels=3, num_classes=len(CLASSES), pretrained=True).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            opt.zero_grad()
            loss = loss_fn(model(batch_to_imagenet(xb, device)), yb.to(device))
            loss.backward()
            opt.step()
            total_loss += loss.item()
        sched.step()
        val_acc, val_details = evaluate(model, val_loader, device)
        print(f"epoch {epoch} loss {total_loss / len(train_loader):.3f} val_acc {val_acc:.4f} {val_details}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"  saved {args.out} (best val_acc {best_acc:.4f})", flush=True)

    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
    test_acc, test_details = evaluate(model, test_loader, device)
    print(f"TEST 2D accuracy (Dataset2/Testing, {len(test_arr)} imgs): {test_acc:.4f} {test_details}", flush=True)
    if brats_test_ids:
        b_acc = evaluate_brats_volumes(model, args.brats_dir, brats_test_ids, device)
        print(f"TEST 3D BraTS unseen glioma accuracy ({len(brats_test_ids)} vols): {b_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
