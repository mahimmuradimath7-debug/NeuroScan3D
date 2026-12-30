# NeuroScan3D (research prototype, NOT for diagnosis)

## Run (Python 3.10+)
    cd scan3d
    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # Linux / macOS
    pip install -r backend/requirements.txt
    python make_sample.py
    uvicorn main:app --app-dir backend

Open http://127.0.0.1:8000 and upload sample_brain.nii.gz.
The 3D viewer loads Plotly from the internet.

## What works
- Upload NIfTI, or a ZIP with one DICOM series
- 3D surface, slice viewer, flagged-area overlay

## Limits
- The detector only flags bright blobs. It will miss problems and flag healthy tissue.
- CT shows bone in 3D only. No fracture detection.
- No login or database. Do not use real patient data or expose it online.

## Next step
Train a segmentation model (MONAI, BraTS dataset) and use it inside backend/model.py.
