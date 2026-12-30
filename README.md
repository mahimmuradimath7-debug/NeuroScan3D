<div align="center">

# 🧠 NeuroScan3D

**Interactive 3D Brain MRI Tumor Segmentation & Disease Classification**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-Medical%20AI-00A8E8)](https://monai.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Plotly 3D](https://img.shields.io/badge/Plotly-3D%20Mesh%20Viewer-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)

Upload a 3D brain MRI scan (`.nii`, `.nii.gz`, or DICOM `.zip`) and explore segmented tumor volumes in **interactive 3D**, scrub through **2D axial slices** with overlay controls, and view **4-class tumor predictions** in seconds.

[Watch Demo](#-demo-video) • [Screenshots](#-screenshots) • [How It Works](#-how-it-works) • [Quick Start](#-quick-start) • [API & Tests](#-api--testing)

</div>

> [!CAUTION]
> **Research prototype only — NOT for clinical diagnosis.** Do not upload real patient data or expose this prototype publicly without authentication and clinical validation.

---

## 🎬 Demo Video

<div align="center">

[![NeuroScan3D Demo Walkthrough](assets/demo-preview.gif)](assets/demo.mp4)

*Click the preview above or open [`assets/demo.mp4`](assets/demo.mp4) for the full 88-second walkthrough (`960×540` MP4).*

</div>

---

## 📸 Screenshots

### 3D MRI Tumor Segmentation & Classification (`BRATS_186.nii.gz`)
![3D MRI Tumor Segmentation and Classification](assets/screenshot-mri-segmentation.png)

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Built-in Sample MRI (<code>BRATS_296.nii.gz</code>)</strong><br/><br/>
      <img src="assets/screenshot-sample-mri.png" alt="Built-in Sample MRI Analysis" />
    </td>
    <td width="50%" align="center">
      <strong>CT 3D Bone Surface Mode</strong><br/><br/>
      <img src="assets/screenshot-ct-mode.png" alt="CT 3D Surface View" />
    </td>
  </tr>
</table>

---

## ✨ Key Capabilities

| Capability | Details |
| :--- | :--- |
| **3D Tumor Segmentation (`UNet3D`)** | Trained MONAI 3D UNet (`channels=(16, 32, 64, 128, 256)`) runs `96×96×96` Gaussian sliding-window inference, keeps up to the top 5 regions (`≥ 50` voxels), and reports voxel counts, volume in **cm³**, and mean confidence. |
| **4-Class Disease Classifier (`EfficientNet-B0`)** | Trained 2D `EfficientNetBN` evaluates up to 7 representative axial slices (`224×224`) to predict **Glioma**, **Meningioma**, **Pituitary Tumor**, or **No Tumor** with full class probability bars. |
| **Interactive 3D & 2D Viewer** | Extracts translucent brain and solid tumor isosurface meshes via `scikit-image` Marching Cubes in Plotly 3D, synced with a scrollable axial slice reviewer (mouse wheel, slider, and `←` / `→` keys). |
| **NIfTI & DICOM ZIP Support** | Automatically canonicalizes `.nii` / `.nii.gz` volumes with `nibabel` and reconstructs single-series zipped DICOM slices sorted by spatial position with `pydicom`. |
| **CT 3D Surface Mode** | Applies a `[-200, 1500]` HU intensity window to render 3D bone surface geometry while disabling MRI tumor inference. |

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["Upload Scan (.nii / .nii.gz / DICOM .zip)"] --> B["Canonical Reorientation & Spacing (load_scan)"]
    B -->|Brain MRI| C["Percentile Normalization (1%–99.5%)"]
    C --> D["UNet3D Sliding-Window (96x96x96)"]
    D --> E["Connected Regions & cm³ Volume"]
    C --> F["EfficientNet-B0 (7 Axial Slices)"]
    D --> F
    E --> G["Marching Cubes 3D Meshes + Axial PNG Slices"]
    F --> G
    B -->|CT Mode| H["HU Window (-200 to 1500): 3D Bone Mesh"]
```

---

## 🚀 Quick Start

**Requirements:** Python 3.10+

```bash
git clone https://github.com/mahimmuradimath7-debug/NeuroScan3D.git
cd NeuroScan3D

python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r backend/requirements.txt
python -m uvicorn main:app --app-dir backend
```

Open **`http://127.0.0.1:8000`** in your browser and either:
1. Click **Load sample MRI** to run inference immediately on the built-in sample scan, or
2. Upload any scan from [`test samples/`](test%20samples/):
   - **3D FLAIR MRI (NIfTI):** `BRATS_041.nii.gz`, `BRATS_151.nii.gz`, `BRATS_186.nii.gz`, `BRATS_283.nii.gz`, `BRATS_296.nii.gz`
   - **3D DICOM Series (ZIP):** `BRATS_186_dicom.zip` (155 slices)
   - **Synthetic Geometric Phantom:** `sample_brain.nii.gz`

---

## 🧪 API & Testing

### Backend Endpoints ([`backend/main.py`](backend/main.py))

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Returns service status and loaded model names (`UNet3D` + `EfficientNetB0`). |
| `POST /api/scans` | Accepts `file` (`.nii`, `.nii.gz`, `.zip`) and `modality` (`mri` or `ct`); returns meshes, diagnosis, regions, and scan ID. |
| `POST /api/scans/sample` | Runs analysis on the built-in sample scan (`BRATS_296.nii.gz` or fallback `sample_brain.nii.gz`). |
| `GET /api/scans/{sid}/slice/{z}` | Streams an axial slice PNG with optional `?overlay=true\|false`. |

### Run End-to-End Tests

```bash
python -m unittest discover -s tests -v
```

### Retraining Scripts

- **3D Segmentation (`tumor.pt`):** `python train.py` — trains the 3D UNet with `DiceCELoss` on BraTS2020 / MSD `Task01_BrainTumour` (70/15/15 split).
- **4-Class Classifier (`tumor_cls.pt`):** `python train_classifier.py` — trains `EfficientNet-B0` on MD5-deduplicated 2D MRI datasets plus BraTS training slices.

---

## 📁 Project Structure

```text
NeuroScan3D/
├── backend/
│   ├── main.py          # FastAPI server, API endpoints & static UI mount
│   ├── model.py         # UNet3D segmentation + EfficientNet-B0 classification
│   ├── preprocess.py    # NIfTI & DICOM ZIP loader + intensity normalization
│   ├── mesh.py          # Marching Cubes 3D surface extraction
│   ├── tumor.pt         # Trained 3D UNet weights
│   └── tumor_cls.pt     # Trained EfficientNet-B0 weights
├── frontend/            # Single-page UI (HTML/CSS/JS + Plotly 3D)
├── test samples/        # Sample NIfTI scans & DICOM ZIP archive
├── tests/test_app.py    # End-to-end ASGI, DICOM, NIfTI & model tests
├── assets/              # Demo video, animated preview GIF & screenshots
├── train.py             # 3D UNet training script
└── train_classifier.py  # 4-class EfficientNet-B0 training script
```

---

## ⚠️ Limitations

- **Not for clinical use:** Prototype built for research and visualization only.
- **In-memory state:** No authentication or database; only the latest 3 analyzed scans remain in memory.
- **3D CDN dependency:** Plotly `2.35.2` loads from `cdn.plot.ly` for the 3D mesh panel; 2D axial slice browsing works offline.
