"""Train a whole-tumor segmenter on FLAIR MRI (BraTS2020 / MSD brain).
Run: python train.py"""
import argparse, glob, os, random, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import h5py
import nibabel as nib
import numpy as np
import torch
from monai.apps import download_and_extract
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from tqdm import tqdm

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
DEFAULT_H5_DIR = os.path.join("3d dataset", "BraTS2020_training_data", "content", "data")
DEFAULT_DATA_DIR = os.path.join("data", "Task01_BrainTumour")
PATCH = 96


def _convert_volume(task):
    """Stack sorted 2D BraTS2020 HDF5 slices into a 3D FLAIR NIfTI image + whole-tumor mask."""
    vid, slice_files, h5_dir, img_out, lab_out = task
    if os.path.exists(img_out) and os.path.exists(lab_out):
        return False
    imgs, msks = [], []
    for fname in slice_files:
        with h5py.File(os.path.join(h5_dir, fname), "r") as hf:
            ch = hf["image"][..., 0].astype(np.float32)  # channel 0 = FLAIR
            bg = float(ch.min())
            fg = np.maximum(ch - bg, 0.0)
            nz = fg[fg > 1e-6]
            if nz.size:
                med = float(np.median(nz))
                if med > 1e-6:
                    fg /= med
            imgs.append(fg)
            msks.append(hf["mask"][:].any(axis=-1).astype(np.uint8))
    affine = np.eye(4, dtype=np.float32)
    nib.save(nib.Nifti1Image(np.stack(imgs, axis=-1), affine), img_out)
    nib.save(nib.Nifti1Image(np.stack(msks, axis=-1), affine), lab_out)
    return True


def prepare_dataset(h5_dir, data_dir, workers=None):
    """Build 3D NIfTI volumes from local HDF5 slices, or fall back to MSD download."""
    images_tr = os.path.join(data_dir, "imagesTr")
    labels_tr = os.path.join(data_dir, "labelsTr")
    if os.path.isdir(h5_dir):
        vols = defaultdict(list)
        for fname in os.listdir(h5_dir):
            m = re.match(r"^volume_(\d+)_slice_(\d+)\.h5$", fname)
            if m:
                vols[int(m.group(1))].append((int(m.group(2)), fname))
        if vols:
            os.makedirs(images_tr, exist_ok=True)
            os.makedirs(labels_tr, exist_ok=True)
            tasks = []
            for vid in sorted(vols):
                ordered = [fn for _, fn in sorted(vols[vid])]
                name = f"BRATS_{vid:03d}.nii.gz"
                img_out = os.path.join(images_tr, name)
                lab_out = os.path.join(labels_tr, name)
                if not (os.path.exists(img_out) and os.path.exists(lab_out)):
                    tasks.append((vid, ordered, h5_dir, img_out, lab_out))
            if tasks:
                max_workers = workers or min(8, os.cpu_count() or 1)
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    list(tqdm(pool.map(_convert_volume, tasks), total=len(tasks), desc="Converting 3D volumes"))
            return
    if not os.path.isdir(data_dir):
        download_and_extract(URL, os.path.join("data", "brain.tar"), "data")


def load(data_dir, name):
    """Load one canonical 3D FLAIR volume and binary whole-tumor mask."""
    img = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "imagesTr", name)))
    vol = img.get_fdata(dtype=np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]  # channel 0 = FLAIR
    lab = nib.as_closest_canonical(nib.load(os.path.join(data_dir, "labelsTr", name))).get_fdata() > 0
    lo, hi = np.percentile(vol, (1, 99.5))  # same as the app's normalize()
    vol = np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1)
    return torch.from_numpy(vol.astype(np.float32))[None], torch.from_numpy(lab.astype(np.float32))[None]


def random_patch(img, lab):
    """Sample a 96^3 training patch, biasing toward tumor-containing regions."""
    pos = lab[0].nonzero()
    if len(pos) and random.random() < 0.7:  # mostly patches containing tumor
        center = pos[random.randrange(len(pos))].tolist()
    else:
        center = [random.randrange(s) for s in img.shape[1:]]
    start = [max(0, min(c - PATCH // 2, s - PATCH)) for c, s in zip(center, img.shape[1:])]
    cut = (slice(None),) + tuple(slice(a, a + PATCH) for a in start)
    x, y = img[cut], lab[cut]
    pad = []
    for s in reversed(x.shape[1:]):
        pad += [0, PATCH - s]
    return torch.nn.functional.pad(x, pad), torch.nn.functional.pad(y, pad)


def eval_dice(model, data_dir, names, device):
    """Compute mean whole-tumor Dice score using sliding-window inference."""
    model.eval()
    scores = []
    with torch.no_grad():
        for name in tqdm(names, desc="Validating", leave=False):
            x, y = load(data_dir, name)
            out = sliding_window_inference(x[None].to(device), (PATCH,) * 3, 2, model)
            p, y = out[0].cpu() > 0, y > 0
            scores.append((2 * (p & y).sum() / (p.sum() + y.sum() + 1e-6)).item())
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description="Train 3D brain tumor segmentation UNet.")
    parser.add_argument("--h5-dir", default=DEFAULT_H5_DIR)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    prepare_dataset(args.h5_dir, args.data_dir)
    ids = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.data_dir, "imagesTr", "BRATS*.nii.gz")))
    if not ids:
        raise RuntimeError(f"No BRATS*.nii.gz files found in {os.path.join(args.data_dir, 'imagesTr')}")
    random.Random(42).shuffle(ids)
    n = len(ids)
    train_ids, val_ids, test_ids = ids[:int(.7 * n)], ids[int(.7 * n):int(.85 * n)], ids[int(.85 * n):]
    print(f"Dataset ready: {n} volumes (train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})", flush=True)
    if args.prepare_only:
        return

    # On Apple Silicon M4, CPU was benchmarked ~2x faster than MPS for 3D UNet bs=1.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device={device} for {args.epochs} epochs", flush=True)

    model = UNet(spatial_dims=3, in_channels=1, out_channels=1,
                 channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(device)
    if args.resume and os.path.exists("tumor.pt"):
        model.load_state_dict(torch.load("tumor.pt", map_location=device, weights_only=True))
        print("Resumed weights from tumor.pt", flush=True)
    loss_fn = DiceCELoss(sigmoid=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        random.shuffle(train_ids)
        for name in tqdm(train_ids, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, y = random_patch(*load(args.data_dir, name))
            if random.random() < 0.5:
                x, y = x.flip(1), y.flip(1)
            x, y = x[None].to(device), y[None].to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch} loss {total / len(train_ids):.3f}", flush=True)
        if epoch % args.val_every == 0 or epoch == args.epochs:
            score = eval_dice(model, args.data_dir, val_ids[:25], device)
            print(f"  validation Dice {score:.3f}", flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(), "tumor.pt")
                print(f"  saved tumor.pt (best Dice {best:.3f})", flush=True)

    model.load_state_dict(torch.load("tumor.pt", map_location=device, weights_only=True))
    print(f"TEST Dice on unseen scans: {eval_dice(model, args.data_dir, test_ids, device):.3f}")


if __name__ == "__main__":
    main()
