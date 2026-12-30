"""End-to-end tests for NeuroScan3D backend ASGI app, preprocessing, and trained models."""
import asyncio
import io
import json
import unittest
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from backend.main import app

ROOT = Path(__file__).resolve().parent.parent


def _encode_multipart(fields=None, files=None):
    """Build a multipart/form-data payload and content-type header."""
    boundary = f"----neuroscan3d-{uuid.uuid4().hex}"
    chunks = []
    for name, value in (fields or {}).items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, (filename, data, content_type) in (files or {}).items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _asgi_request(method, path, query_string="", body=b"", headers=None):
    """Invoke the FastAPI ASGI app directly in-process without opening network ports."""
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query_string.encode(),
        "headers": raw_headers,
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 8000),
    }
    sent_body = False
    status_code = 500
    resp_headers = {}
    resp_chunks = []

    disconnect_event = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = {k.decode().lower(): v.decode() for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                disconnect_event.set()

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(resp_chunks)


def _build_dicom_zip_bytes(num_slices=10, size=32):
    """Create an in-memory ZIP holding a minimal valid 3D DICOM series."""
    buf = io.BytesIO()
    series_uid = generate_uid()
    study_uid = generate_uid()
    with zipfile.ZipFile(buf, "w") as zf:
        for idx in range(num_slices):
            meta = Dataset()
            meta.MediaStorageSOPClassUID = MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian

            ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.is_little_endian = True
            ds.is_implicit_VR = False
            ds.SOPClassUID = meta.MediaStorageSOPClassUID
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = series_uid
            ds.Modality = "MR"
            ds.Rows = size
            ds.Columns = size
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0
            ds.PixelSpacing = [1.0, 1.0]
            ds.SliceThickness = 2.0
            ds.ImagePositionPatient = [0.0, 0.0, float(idx * 2)]
            ds.InstanceNumber = idx + 1

            arr = np.zeros((size, size), dtype=np.uint16)
            arr[6:size - 6, 6:size - 6] = 200
            ds.PixelData = arr.tobytes()

            dcm_buf = io.BytesIO()
            pydicom.dcmwrite(dcm_buf, ds, enforce_file_format=True)
            zf.writestr(f"slice_{idx:03d}.dcm", dcm_buf.getvalue())
    return buf.getvalue()


class NeuroScan3DTests(unittest.TestCase):
    def test_health_and_frontend(self):
        status, _, raw = _asgi_request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(raw),
            {
                "status": "ok",
                "model_loaded": True,
                "detector": "UNet3D",
                "classifier": "EfficientNetB0",
                "classes": ["glioma", "meningioma", "notumor", "pituitary"],
            },
        )

        status, _, html = _asgi_request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"NeuroScan3D", html)

        for asset in ("/app.js", "/style.css"):
            st, _, content = _asgi_request("GET", asset)
            self.assertEqual(st, 200)
            self.assertGreater(len(content), 100)

    def test_sample_mri_segmentation_and_slices(self):
        payload, ctype = _encode_multipart(fields={"modality": "mri"})
        status, _, raw = _asgi_request(
            "POST", "/api/scans/sample", body=payload, headers={"content-type": ctype, "content-length": str(len(payload))}
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertEqual(body["modality"], "mri")
        self.assertGreaterEqual(body["slices"], 8)
        self.assertTrue(body["regions"], "Expected trained UNet to segment tumor on BRATS_296")
        self.assertIsNotNone(body["body"])
        self.assertIsNotNone(body["flag"])
        first = body["regions"][0]
        self.assertIn("confidence", first)
        self.assertIn("volume_cm3", first)
        diag = body["diagnosis"]
        self.assertIsNotNone(diag)
        self.assertEqual(diag["label"], "glioma")
        self.assertEqual(set(diag["probabilities"].keys()), {"glioma", "meningioma", "notumor", "pituitary"})
        self.assertTrue(diag["slices_evaluated"])

        z = first["center"][2]
        s1, h1, png_ov = _asgi_request("GET", f"/api/scans/{body['id']}/slice/{z}", query_string="overlay=true")
        s2, _, png_raw = _asgi_request("GET", f"/api/scans/{body['id']}/slice/{z}", query_string="overlay=false")
        self.assertEqual(s1, 200)
        self.assertEqual(h1["content-type"], "image/png")
        self.assertEqual(s2, 200)
        self.assertNotEqual(png_ov, png_raw)
        img = Image.open(io.BytesIO(png_ov))
        self.assertEqual(img.mode, "RGB")

        bad_s, _, _ = _asgi_request("GET", f"/api/scans/{body['id']}/slice/{body['slices'] + 5}")
        self.assertEqual(bad_s, 404)

    def test_small_nifti_and_ct_mode(self):
        sample_bytes = (ROOT / "sample_brain.nii.gz").read_bytes()
        payload, ctype = _encode_multipart(
            fields={"modality": "mri"},
            files={"file": ("sample_brain.nii.gz", sample_bytes, "application/gzip")},
        )
        status, _, raw = _asgi_request(
            "POST", "/api/scans", body=payload, headers={"content-type": ctype, "content-length": str(len(payload))}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["shape"], [96, 96, 64])

        payload_ct, ctype_ct = _encode_multipart(
            fields={"modality": "ct"},
            files={"file": ("sample_brain.nii.gz", sample_bytes, "application/gzip")},
        )
        status_ct, _, raw_ct = _asgi_request(
            "POST", "/api/scans", body=payload_ct, headers={"content-type": ctype_ct, "content-length": str(len(payload_ct))}
        )
        self.assertEqual(status_ct, 200)
        ct_body = json.loads(raw_ct)
        self.assertEqual(ct_body["regions"], [])
        self.assertIsNone(ct_body["flag"])
        self.assertIsNone(ct_body["diagnosis"])

    def test_dicom_zip_upload(self):
        zbytes = _build_dicom_zip_bytes(num_slices=10, size=32)
        payload, ctype = _encode_multipart(
            fields={"modality": "mri"},
            files={"file": ("series.zip", zbytes, "application/zip")},
        )
        status, _, raw = _asgi_request(
            "POST", "/api/scans", body=payload, headers={"content-type": ctype, "content-length": str(len(payload))}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["shape"], [32, 32, 10])

    def test_error_cases(self):
        payload, ctype = _encode_multipart(
            fields={"modality": "mri"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        status, _, _ = _asgi_request(
            "POST", "/api/scans", body=payload, headers={"content-type": ctype, "content-length": str(len(payload))}
        )
        self.assertEqual(status, 400)

        missing, _, _ = _asgi_request("GET", "/api/scans/nonexistent/slice/0")
        self.assertEqual(missing, 404)


if __name__ == "__main__":
    unittest.main()
