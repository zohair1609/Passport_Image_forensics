"""
Document Processor API (FastAPI) — core-integrated, stream-friendly, with image previews
----------------------------------------------------------------------------------------
- Uses core/document_processor (falls back to local document_processor.py if needed).
- Streams uploads to disk to handle large files without high RAM usage.
- Configurable max upload size via env var MAX_IMAGE_MB (default 100 MB).
- Adds image-friendly endpoints for FastAPI docs:
    * POST /process-image         -> returns image/jpeg (renders inline in Swagger UI)
    * POST /process-with-preview  -> JSON + data URL (easy to paste into HTML)
- MRZ is not exposed anywhere.

Run from project root:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from typing import Dict, Optional, List

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Prefer the project layout: document_processor_project/core/document_processor.py
try:
    from core.document_processor import OptimizedHybridDocumentProcessor, ProcessingConfig  # type: ignore
except Exception:
    # Fallback to local file (useful if you’re testing in a flat folder)
    from document_processor import OptimizedHybridDocumentProcessor, ProcessingConfig  # type: ignore

API_VERSION = "1.1.0"
JPEG_QUALITY_DEFAULT = 95

# Configurable limit: default 100 MB. Override with env var MAX_IMAGE_MB=200, etc.
MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "100"))
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024

# Read multipart uploads in 1 MB chunks
CHUNK_SIZE = 1024 * 1024  # 1MB


# ---------------- Presets -> ProcessingConfig ----------------
def make_config(preset: str, profiling: bool = False) -> ProcessingConfig:
    """
    Map simple 'preset' strings to ProcessingConfig knobs in core/document_processor.py
    """
    preset = (preset or "balanced").lower()
    cfg = ProcessingConfig()
    cfg.enable_profiling = bool(profiling)

    if preset in ("fast", "turbo"):
        cfg.detect_max_side = 420
        cfg.skew_thumbnail_size = 160
        cfg.confidence_threshold = 0.86
        cfg.grabcut_iterations = 1
    elif preset in ("balanced", "default"):
        # You had 510 here — keeping your choice
        cfg.detect_max_side = 510
        cfg.skew_thumbnail_size = 200
        cfg.confidence_threshold = 0.85
        cfg.grabcut_iterations = 2
    elif preset in ("quality", "max", "accurate"):
        cfg.detect_max_side = 640
        cfg.skew_thumbnail_size = 300
        cfg.confidence_threshold = 0.83
        cfg.grabcut_iterations = 3
    else:
        # Unknown preset: fall back to balanced defaults
        cfg.detect_max_side = 510
        cfg.skew_thumbnail_size = 200
        cfg.confidence_threshold = 0.85
        cfg.grabcut_iterations = 2

    return cfg


# -------------------- Models --------------------
class ProcessResponse(BaseModel):
    rotation_angle: float
    skew_angle: float
    canonical_rotation: int
    processing_time_ms: float
    original_shape: List[int]
    final_shape: List[int]
    image_base64: str = Field(..., description="JPEG-encoded cropped/deskewed image (base64)")
    timings: Optional[Dict[str, float]] = None


class ProcessResponseWithPreview(ProcessResponse):
    image_data_url: str = Field(
        ...,
        description="data:image/jpeg;base64,... (convenient for HTML previews)"
    )


# -------------------- Utils --------------------
def save_upload_to_tmp(upload: UploadFile, max_bytes: int = MAX_IMAGE_BYTES) -> str:
    """
    Stream the uploaded file to a temp file, enforcing a size cap.
    Returns the temp file path.
    """
    total = 0
    tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    try:
        while True:
            chunk = upload.file.read(CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(status_code=413, detail=f"Image too large (>{max_bytes} bytes)")
            tmp.write(chunk)
        tmp.flush()
        return tmp.name
    finally:
        tmp.close()


def _encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise HTTPException(status_code=500, detail="JPEG encoding failed")
    return buf.tobytes()


def _downscale_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Optionally downscale image so max(width,height) == max_side (keeps aspect)."""
    if max_side is None or max_side <= 0:
        return bgr
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return bgr
    scale = max_side / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# -------------------- App --------------------
app = FastAPI(title="Document Processor API", version=API_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Routes --------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": API_VERSION}


# If Swagger UI spins, check this first (bypasses UI/asset loading)
@app.get("/schema")
def schema():
    return JSONResponse(app.openapi())


@app.post("/process", response_model=ProcessResponse)
async def process_document(
    file: UploadFile = File(...),
    padding: int = Form(10),
    preset: str = Form("balanced"),
    profiling: bool = Form(False),
    jpeg_quality: int = Form(JPEG_QUALITY_DEFAULT),
    debug: bool = Form(False),
    # Optional: downscale output image before encoding to base64 (JSON stays lighter)
    downscale_max_side: int = Form(0, description="Max side length for output preview (0 = no downscale)"),
):
    # Stream to a temp file (enforces size without holding in memory)
    tmp_path = save_upload_to_tmp(file, MAX_IMAGE_BYTES)

    try:
        cfg = make_config(preset, profiling=profiling)
        processor = OptimizedHybridDocumentProcessor(
            padding=padding,
            config=cfg,
            use_mrz_orientation=False,  # explicitly disabled
        )
        result = processor.process_image(tmp_path, padding=padding, debug=debug)

        bgr = result.get("cropped_image")
        if bgr is None:
            raise HTTPException(status_code=500, detail="Processing failed (no cropped image)")

        if downscale_max_side and downscale_max_side > 0:
            bgr = _downscale_max_side(bgr, downscale_max_side)

        jpeg_bytes = _encode_jpeg(bgr, jpeg_quality)
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")

        return {
            "rotation_angle": float(result.get("rotation_angle", 0.0)),
            "skew_angle": float(result.get("skew_angle", 0.0)),
            "canonical_rotation": int(result.get("canonical_rotation", 0)),
            "processing_time_ms": float(result.get("processing_time_ms", 0.0)),
            "original_shape": [int(x) for x in (result.get("original_shape") or (0, 0, 0))],
            "final_shape": [int(x) for x in (result.get("final_shape") or (0, 0, 0))],
            "image_base64": b64,
            "timings": result.get("timings"),
        }
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


# --- NEW: image endpoint that renders inline in Swagger UI ---
@app.post(
    "/process-image",
    responses={200: {"content": {"image/jpeg": {}}}},  # tells Swagger to preview the image
)
async def process_document_image(
    file: UploadFile = File(...),
    padding: int = Form(10),
    preset: str = Form("balanced"),
    profiling: bool = Form(False),
    jpeg_quality: int = Form(JPEG_QUALITY_DEFAULT),
    debug: bool = Form(False),
    # Optional: downscale image to make the preview smaller/lighter
    downscale_max_side: int = Form(1200, description="Max side length for returned JPEG"),
):
    tmp_path = save_upload_to_tmp(file, MAX_IMAGE_BYTES)
    try:
        cfg = make_config(preset, profiling=profiling)
        processor = OptimizedHybridDocumentProcessor(
            padding=padding,
            config=cfg,
            use_mrz_orientation=False,
        )
        result = processor.process_image(tmp_path, padding=padding, debug=debug)
        bgr = result.get("cropped_image")
        if bgr is None:
            raise HTTPException(status_code=500, detail="Processing failed")

        # Make the preview manageable
        if downscale_max_side and downscale_max_side > 0:
            bgr = _downscale_max_side(bgr, downscale_max_side)

        jpeg_bytes = _encode_jpeg(bgr, jpeg_quality)
        return StreamingResponse(io.BytesIO(jpeg_bytes), media_type="image/jpeg")
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


# --- NEW: JSON + data URL (handy for quick HTML embedding) ---
@app.post("/process-with-preview", response_model=ProcessResponseWithPreview)
async def process_document_with_preview(
    file: UploadFile = File(...),
    padding: int = Form(10),
    preset: str = Form("balanced"),
    profiling: bool = Form(False),
    jpeg_quality: int = Form(JPEG_QUALITY_DEFAULT),
    debug: bool = Form(False),
    downscale_max_side: int = Form(800, description="Max side length for data URL preview"),
):
    tmp_path = save_upload_to_tmp(file, MAX_IMAGE_BYTES)
    try:
        cfg = make_config(preset, profiling=profiling)
        processor = OptimizedHybridDocumentProcessor(
            padding=padding,
            config=cfg,
            use_mrz_orientation=False,
        )
        result = processor.process_image(tmp_path, padding=padding, debug=debug)
        bgr = result.get("cropped_image")
        if bgr is None:
            raise HTTPException(status_code=500, detail="Processing failed (no cropped image)")

        if downscale_max_side and downscale_max_side > 0:
            bgr_preview = _downscale_max_side(bgr, downscale_max_side)
        else:
            bgr_preview = bgr

        jpeg_bytes = _encode_jpeg(bgr, jpeg_quality)
        jpeg_preview_bytes = _encode_jpeg(bgr_preview, jpeg_quality)

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        b64_preview = base64.b64encode(jpeg_preview_bytes).decode("ascii")

        return {
            "rotation_angle": float(result.get("rotation_angle", 0.0)),
            "skew_angle": float(result.get("skew_angle", 0.0)),
            "canonical_rotation": int(result.get("canonical_rotation", 0)),
            "processing_time_ms": float(result.get("processing_time_ms", 0.0)),
            "original_shape": [int(x) for x in (result.get("original_shape") or (0, 0, 0))],
            "final_shape": [int(x) for x in (result.get("final_shape") or (0, 0, 0))],
            "image_base64": b64,
            "image_data_url": f"data:image/jpeg;base64,{b64_preview}",
            "timings": result.get("timings"),
        }
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


@app.post("/process-multi")
async def process_multiple(
    files: list[UploadFile] = File(...),
    padding: int = Form(10),
    preset: str = Form("balanced"),
    profiling: bool = Form(False),
    jpeg_quality: int = Form(JPEG_QUALITY_DEFAULT),
    debug: bool = Form(False),
    downscale_max_side: int = Form(0),
):
    out = []
    for f in files:
        tmp_path = None
        try:
            tmp_path = save_upload_to_tmp(f, MAX_IMAGE_BYTES)
            cfg = make_config(preset, profiling=profiling)
            processor = OptimizedHybridDocumentProcessor(
                padding=padding,
                config=cfg,
                use_mrz_orientation=False,
            )
            result = processor.process_image(tmp_path, padding=padding, debug=debug)

            bgr = result.get("cropped_image")
            if bgr is None:
                raise RuntimeError("No cropped image")

            if downscale_max_side and downscale_max_side > 0:
                bgr = _downscale_max_side(bgr, downscale_max_side)

            jpeg_bytes = _encode_jpeg(bgr, jpeg_quality)
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")

            out.append({
                "filename": f.filename,
                "rotation_angle": float(result.get("rotation_angle", 0.0)),
                "skew_angle": float(result.get("skew_angle", 0.0)),
                "canonical_rotation": int(result.get("canonical_rotation", 0)),
                "processing_time_ms": float(result.get("processing_time_ms", 0.0)),
                "original_shape": [int(x) for x in (result.get("original_shape") or (0, 0, 0))],
                "final_shape": [int(x) for x in (result.get("final_shape") or (0, 0, 0))],
                "image_base64": b64,
                "timings": result.get("timings"),
            })
        except HTTPException as e:
            out.append({"filename": f.filename, "error": e.detail})
        except Exception as ex:
            out.append({"filename": f.filename, "error": str(ex)})
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    return {"results": out}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
