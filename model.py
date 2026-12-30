"""Trained 3D UNet tumor detector and 2D EfficientNet-B0 tumor-type classifier. Synced with backend/model.py."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.networks.nets import EfficientNetBN, UNet
from PIL import Image
from scipy import ndimage

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "tumor.pt"
CLS_MODEL_PATH = BASE_DIR / "tumor_cls.pt"

CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_INFO = {
    "glioma": ("Glioma", "Intra-axial brain tumor pattern"),
    "meningioma": ("Meningioma", "Extra-axial / dural-based tumor pattern"),
    "notumor": ("No Tumor", "No tumor pattern detected on evaluated slices"),
    "pituitary": ("Pituitary Tumor", "Sellar / pituitary region tumor pattern"),
}
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

net = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
)
net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
net.eval()

cls_net = EfficientNetBN("efficientnet-b0", spatial_dims=2, in_channels=3, num_classes=len(CLASSES), pretrained=False)
cls_net.load_state_dict(torch.load(CLS_MODEL_PATH, map_location="cpu", weights_only=True))
cls_net.eval()


def detect(vol):
    """Run sliding-window 3D segmentation on a normalized 0..1 volume."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    x = torch.from_numpy(arr)[None, None]
    with torch.no_grad():
        logits = sliding_window_inference(x, (96, 96, 96), 2, net, overlap=0.25, mode="gaussian")[0, 0].numpy()

    pred = logits > 0
    labels, count = ndimage.label(pred)
    if count == 0:
        return np.zeros(arr.shape, dtype=bool), []

    sizes = np.bincount(labels.ravel())[1:]
    keep = [int(i) + 1 for i in np.argsort(sizes)[::-1][:5] if sizes[i] >= 50]
    if not keep:
        return np.zeros(arr.shape, dtype=bool), []

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    mask = np.zeros(arr.shape, dtype=bool)
    regions = []
    for k in keep:
        comp = labels == k
        mask |= comp
        cy, cx, cz = ndimage.center_of_mass(comp)
        center = [
            int(np.clip(round(cy), 0, arr.shape[0] - 1)),
            int(np.clip(round(cx), 0, arr.shape[1] - 1)),
            int(np.clip(round(cz), 0, arr.shape[2] - 1)),
        ]
        regions.append({
            "voxels": int(sizes[k - 1]),
            "center": center,
            "confidence": round(float(probs[comp].mean()), 3),
        })
    return mask, regions


def _prepare_slice(arr2d, size=224):
    """Normalize a 2D axial slice and resize to ImageNet-scaled 3-channel tensor."""
    sl = np.asarray(arr2d, dtype=np.float32)
    lo, hi = np.percentile(sl, (1, 99.5))
    norm = np.clip((sl - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    im = Image.fromarray((norm * 255.0).round().astype(np.uint8), mode="L").resize((size, size), Image.Resampling.BILINEAR)
    t = torch.from_numpy(np.array(im, dtype=np.float32)).div_(255.0)
    return t.unsqueeze(0).repeat(3, 1, 1)


def classify(vol, mask=None):
    """Predict tumor/disease type across representative axial slices of a 3D MRI volume."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    depth = arr.shape[2]
    if mask is not None and mask.any():
        areas = mask.sum(axis=(0, 1))
        valid_z = np.where(areas >= 25)[0]
        if len(valid_z) == 0:
            valid_z = np.where(areas > 0)[0]
    else:
        brain_areas = (arr > 0.1).sum(axis=(0, 1))
        valid_z = np.where(brain_areas >= 100)[0]
        if len(valid_z) >= 5:
            valid_z = valid_z[len(valid_z) // 5 : (4 * len(valid_z)) // 5]
        if len(valid_z) == 0:
            valid_z = np.arange(depth)

    picks = valid_z[np.linspace(0, len(valid_z) - 1, min(7, len(valid_z)), dtype=int)]
    batch = torch.stack([_prepare_slice(np.rot90(arr[:, :, int(z)])) for z in picks])
    batch = (batch - _IMAGENET_MEAN) / _IMAGENET_STD

    with torch.no_grad():
        mean_probs = F.softmax(cls_net(batch), dim=1).mean(dim=0).numpy()

    top_idx = int(np.argmax(mean_probs))
    label = CLASSES[top_idx]
    display_name, description = CLASS_INFO[label]
    return {
        "label": label,
        "display_name": display_name,
        "description": description,
        "confidence": round(float(mean_probs[top_idx]), 3),
        "probabilities": {cls: round(float(mean_probs[i]), 3) for i, cls in enumerate(CLASSES)},
        "slices_evaluated": [int(z) for z in picks],
    }
