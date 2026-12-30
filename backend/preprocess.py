"""Load NIfTI files, or a ZIP holding one DICOM series."""
import io
import zipfile
import nibabel as nib
import numpy as np
import pydicom


def load_scan(path, name):
    """Load a 3D NIfTI volume or zipped DICOM series and return (data, spacing)."""
    lower = name.lower()
    if lower.endswith((".nii", ".nii.gz")):
        img = nib.as_closest_canonical(nib.load(path))
        data = img.get_fdata(dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        spacing = img.header.get_zooms()[:3]
    elif lower.endswith(".zip"):
        data, spacing = load_dicom_zip(path)
    else:
        raise ValueError("Upload a .nii, .nii.gz or a .zip of DICOM files.")
    if data.ndim != 3 or min(data.shape) < 8:
        raise ValueError("The scan needs to be a 3D volume with at least 8 slices.")
    return np.nan_to_num(data, copy=False), [max(float(s), 0.1) for s in spacing]


def load_dicom_zip(path):
    """Read and stack a single DICOM series from a ZIP archive into (X, Y, Z) order."""
    slices = []
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > 1_000_000_000:
            raise ValueError("The ZIP is too large.")
        for info in z.infolist():
            if info.is_dir():
                continue
            try:
                d = pydicom.dcmread(io.BytesIO(z.read(info.filename)))
                _ = d.pixel_array
                slices.append(d)
            except Exception:
                continue
    if not slices:
        raise ValueError("No readable DICOM images were found in the ZIP.")
    if len({d.get("SeriesInstanceUID") for d in slices}) > 1:
        raise ValueError("The ZIP has several series. Upload one series at a time.")
    shapes = {s.pixel_array.shape for s in slices}
    if len(shapes) > 1:
        raise ValueError("DICOM slices in the ZIP do not share the same resolution.")

    def _z_key(d):
        pos = d.get("ImagePositionPatient")
        if pos is not None and len(pos) >= 3:
            return float(pos[2])
        return float(d.get("InstanceNumber") or 0)

    slices.sort(key=_z_key)
    vol = np.stack([
        d.pixel_array.astype(np.float32) * float(d.get("RescaleSlope", 1) or 1)
        + float(d.get("RescaleIntercept", 0) or 0)
        for d in slices
    ])
    px = slices[0].get("PixelSpacing") or [1, 1]
    row, col = float(px[0]), float(px[1])
    dz = float(slices[0].get("SliceThickness") or 1)
    if len(slices) > 1:
        p0 = slices[0].get("ImagePositionPatient")
        p1 = slices[1].get("ImagePositionPatient")
        if p0 is not None and p1 is not None and len(p0) >= 3 and len(p1) >= 3:
            dz = abs(float(p1[2]) - float(p0[2])) or dz
    return vol.transpose(2, 1, 0), (col, row, dz)


def normalize(vol):
    """Clip intensities to the 1st-99.5th percentile range and scale to float32 [0, 1]."""
    lo, hi = np.percentile(vol, (1, 99.5))
    return np.clip((vol - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
