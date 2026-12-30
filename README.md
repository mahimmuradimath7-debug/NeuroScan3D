# NeuroScan3D

3D brain MRI tumor segmentation and disease classification prototype powered by a trained MONAI 3D UNet segmenter (`backend/tumor.pt`), an EfficientNet-B0 4-class classifier (`backend/tumor_cls.pt`), FastAPI, and Plotly 3D.

> **Research prototype only — NOT for clinical diagnosis.**

## Demo Video

[![NeuroScan3D Demo Video](assets/demo-preview.gif)](assets/demo.mp4)

> Click the preview above or open [`assets/demo.mp4`](assets/demo.mp4) to watch the full demo walkthrough (`88s`, compressed from `software demo.mov` for GitHub).

## Screenshots

### 3D MRI Tumor Segmentation & Classification (`BRATS_186.nii.gz`)
![3D MRI Tumor Segmentation and Classification](assets/screenshot-mri-segmentation.png)

### Built-in Sample MRI Analysis (`BRATS_296.nii.gz`)
![Built-in Sample MRI Analysis](assets/screenshot-sample-mri.png)

### CT 3D Surface Mode
![CT 3D Surface View](assets/screenshot-ct-mode.png)

## Features

- **3D Tumor Segmentation (`UNet3D`)**: MONAI 3D UNet (`96×96×96` sliding-window inference) segments whole-tumor regions and computes per-region voxel counts, volumes in $\text{cm}^3$, and mean confidence scores.
- **4-Class Disease Classification (`EfficientNet-B0`)**: Predicts **Glioma**, **Meningioma**, **Pituitary Tumor**, or **No Tumor** across representative axial slices with class probability bars.
- **Interactive 3D & 2D Viewer**:
  - Rotatable Plotly 3D brain surface + tumor mesh (`scikit-image` marching cubes) with toggleable tumor visibility and camera reset.
  - Axial slice reviewer with red segmentation overlay toggle, slider, mouse-wheel, and `←` / `→` keyboard navigation.
- **Supported Formats**: `.nii`, `.nii.gz` (NIfTI) and `.zip` archives containing a single 3D DICOM series.
- **CT Mode**: Renders 3D bone surface isosurfaces (`[-200, 1500]` HU window) with MRI tumor detection/classification disabled.

## Run Locally (Python 3.10+)

```bash
git clone https://github.com/mahimmuradimath7-debug/NeuroScan3D.git
cd NeuroScan3D
python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows
pip install -r backend/requirements.txt
python -m uvicorn main:app --app-dir backend
```

Open `http://127.0.0.1:8000` in your browser, click **Load sample MRI**, or upload any file from [`test samples/`](test%20samples/) (such as `BRATS_186.nii.gz`, `BRATS_186_dicom.zip`, or `sample_brain.nii.gz`).

## Training & Testing

- **Run end-to-end tests:**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Train 3D UNet segmenter:** `python train.py` (uses `data/Task01_BrainTumour` or downloads MSD BrainTumour)
- **Train 4-class classifier:** `python train_classifier.py` (uses 2D classification datasets plus BraTS training slices)

## Limits

- Research prototype only — not validated for clinical or diagnostic use.
- No login or persistent storage (only the latest 3 scans stay in memory); do not upload real patient data or expose the server publicly.
- The 3D viewer loads Plotly from CDN (`cdn.plot.ly`); 2D axial slice review continues working offline.
