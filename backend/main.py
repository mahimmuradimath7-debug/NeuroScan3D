import io
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy import ndimage

try:
    from backend.mesh import build_mesh
    from backend.model import CLASSES, classify, detect
    from backend.preprocess import load_scan, normalize
except ImportError:
    from mesh import build_mesh
    from model import CLASSES, classify, detect
    from preprocess import load_scan, normalize

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_CANDIDATES = (
    ROOT_DIR / "data" / "Task01_BrainTumour" / "imagesTr" / "BRATS_296.nii.gz",
    ROOT_DIR / "sample_brain.nii.gz",
)

app = FastAPI(title="NeuroScan3D")
SCANS = {}  # kept in memory only; the latest 3
SCANS_LOCK = threading.Lock()


def _analyze_volume(raw, spacing, modality, source_name):
    """Normalize a 3D volume, run tumor segmentation for MRI, and build 3D meshes."""
    if modality == "ct":  # CT: 3D bone view only, no detector
        vol = normalize(np.clip(raw, -200, 1500))
        level, mask, regions, diagnosis = (300 + 200) / 1700, np.zeros(raw.shape, bool), [], None
    else:
        vol = normalize(raw)
        level, (mask, regions) = 0.15, detect(vol)
        diagnosis = classify(vol, mask)

    voxel_cm3 = (spacing[0] * spacing[1] * spacing[2]) / 1000.0
    enriched_regions = [
        {**r, "volume_cm3": round(r["voxels"] * voxel_cm3, 2)}
        for r in regions
    ]
    total_voxels = sum(r["voxels"] for r in enriched_regions)

    sid = uuid.uuid4().hex
    with SCANS_LOCK:
        SCANS[sid] = ((vol * 255).astype(np.uint8), mask)
        while len(SCANS) > 3:
            SCANS.pop(next(iter(SCANS)))

    return {
        "id": sid,
        "filename": source_name,
        "modality": modality,
        "slices": int(vol.shape[2]),
        "shape": [int(s) for s in vol.shape],
        "spacing": [round(float(s), 2) for s in spacing],
        "total_voxels": int(total_voxels),
        "total_volume_cm3": round(total_voxels * voxel_cm3, 2),
        "diagnosis": diagnosis,
        "regions": enriched_regions,
        "body": build_mesh(vol, level, spacing),
        "flag": build_mesh(ndimage.gaussian_filter(mask.astype(np.float32), 1), 0.4, spacing)
        if mask.any()
        else None,
    }


@app.get("/api/health")
def health():
    """Return service and model readiness status."""
    return {
        "status": "ok",
        "model_loaded": True,
        "detector": "UNet3D",
        "classifier": "EfficientNetB0",
        "classes": list(CLASSES),
    }


@app.post("/api/scans")
def upload(file: UploadFile = File(...), modality: str = Form("mri")):
    """Analyze an uploaded NIfTI or zipped DICOM scan."""
    name = file.filename or ""
    suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else Path(name).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp.flush()
        try:
            raw, spacing = load_scan(tmp.name, name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            raise HTTPException(400, "Could not read this file. Check that it is a valid scan.")
    return _analyze_volume(raw, spacing, modality, name)


@app.post("/api/scans/sample")
def analyze_sample(modality: str = Form("mri")):
    """Load and analyze a built-in sample MRI scan for quick demonstration."""
    sample_path = next((p for p in SAMPLE_CANDIDATES if p.is_file()), None)
    if sample_path is None:
        raise HTTPException(404, "No sample scan file was found on the server.")
    raw, spacing = load_scan(str(sample_path), sample_path.name)
    return _analyze_volume(raw, spacing, modality, sample_path.name)


@app.get("/api/scans/{sid}/slice/{z}")
def get_slice(sid: str, z: int, overlay: bool = True):
    """Render an axial slice as a PNG with optional segmentation overlay."""
    with SCANS_LOCK:
        entry = SCANS.get(sid)
    if entry is None:
        raise HTTPException(404, "Scan expired. Upload it again.")
    vol, mask = entry
    if not 0 <= z < vol.shape[2]:
        raise HTTPException(404, "No such slice.")
    rgb = np.stack([vol[:, :, z]] * 3, -1)
    if overlay:
        m = mask[:, :, z]
        rgb[m] = (rgb[m] * 0.45 + np.array([255, 60, 40]) * 0.55).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(np.rot90(rgb).copy()).save(out, "PNG")
    return Response(
        out.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


app.mount("/", StaticFiles(directory=ROOT_DIR / "frontend", html=True))
