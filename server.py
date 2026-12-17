"""Lamina web app: FastAPI backend for the basement membrane pipeline.

The browser uploads a NeXus file, then opens two event streams (Server-Sent
Events). Each pipeline stage sends an event when it starts and when it ends, so
the page can light up the matching block of the architecture diagram.

Run from the repository root:

    uv run --with-requirements requirements.txt uvicorn server:app --port 8000

then open http://localhost:8000.
"""
from __future__ import annotations

import io
import json
import queue
import shutil
import tempfile
import threading
import time
import uuid
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from bmseg.io.nexus import NexusImage

ROOT = Path(__file__).parent
WEB = ROOT / "web"
EXAMPLE_PATH = ROOT / "examples" / "Os80_IIb_46.nxs"
CHECKPOINT_PATH = ROOT / "models" / "unet_final.pt"
# The U-Net was trained on 3.38, 5.51 and 15.61 nm/px; coarser images are less reliable.
TRAINED_MAX_PX_NM = 16.0
WORK = Path(tempfile.gettempdir()) / "lamina_jobs"
WORK.mkdir(exist_ok=True)

app = FastAPI(title="Lamina")
_jobs: dict[str, dict] = {}
_model = None
_model_lock = threading.Lock()


def get_model():
    """Load the final U-Net once and share it between requests."""
    global _model
    with _model_lock:
        if _model is None:
            import torch

            from bmseg.segment.unet import UNetModel

            _model = UNetModel.load(CHECKPOINT_PATH)
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        return _model


# ---------------------------------------------------------------- jobs
def _to_uint8(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, [0.5, 99.5])
    return (np.clip((image.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _new_job(path: Path, name: str) -> dict:
    try:
        nexus = NexusImage(path)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise HTTPException(400, f"Could not read a TEM image from this NeXus file ({error}).")
    job_id = uuid.uuid4().hex[:12]
    folder = WORK / job_id
    folder.mkdir()
    Image.fromarray(_to_uint8(nexus.image)).save(folder / "image.jpg", quality=88)
    px = nexus.pixel_width_nm
    job = {
        "id": job_id, "name": name, "path": path, "folder": folder, "nexus": nexus, "mask": None, "prob": None,
        "info": {
            "job": job_id, "name": name, "width": int(nexus.width_px), "height": int(nexus.height_px),
            "px_nm": px, "fov_um": nexus.field_width_um, "title": nexus.metadata.get("title"),
            "outside_training": bool(px is not None and px > TRAINED_MAX_PX_NM),
        },
    }
    _jobs[job_id] = job
    return job


def _job(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(404, "Unknown job. Upload the file again.")
    return _jobs[job_id]


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".nxs"):
        raise HTTPException(400, "Please upload a NeXus (.nxs) file.")
    path = WORK / f"{uuid.uuid4().hex}.nxs"
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return _new_job(path, Path(file.filename).name)["info"]


@app.post("/api/example")
def example():
    return _new_job(EXAMPLE_PATH, EXAMPLE_PATH.name)["info"]


@app.get("/api/job/{job_id}/image.jpg")
def image(job_id: str):
    return FileResponse(_job(job_id)["folder"] / "image.jpg", media_type="image/jpeg")


@app.get("/api/job/{job_id}/mask.png")
def mask_png(job_id: str):
    mask = _job(job_id)["mask"]
    if mask is None:
        raise HTTPException(404, "Run the segmentation first.")
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[mask] = (94, 234, 212, 170)
    data = io.BytesIO()
    Image.fromarray(rgba).save(data, format="PNG")
    return Response(data.getvalue(), media_type="image/png")


# ---------------------------------------------------------------- streaming
def _stream(work):
    """Run `work(emit)` in a thread and forward its events as Server-Sent Events."""
    events: queue.Queue = queue.Queue()

    def emit(stage: str, state: str = "run", **data):
        events.put({"stage": stage, "state": state, **data})

    def runner():
        t0 = time.time()
        try:
            work(emit)
        except Exception as error:  # report any failure to the page instead of hanging
            emit("error", "error", message=f"{type(error).__name__}: {error}")
        finally:
            events.put({"stage": "end", "seconds": round(time.time() - t0, 2)})

    threading.Thread(target=runner, daemon=True).start()

    def body():
        while True:
            event = events.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["stage"] == "end":
                break

    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/job/{job_id}/segment")
def segment(job_id: str):
    job = _job(job_id)

    def work(emit):
        import torch
        from skimage import filters, measure, transform

        from bmseg.postprocess import postprocess
        from bmseg.segment.classical import _prepare, air_mask, context_features

        nexus, px = job["nexus"], job["nexus"].pixel_width_nm
        if px is None or not isfinite(px) or px <= 0:
            raise ValueError("The U-Net needs a positive pixel width in nanometres.")
        emit("load", "ok", text=f"{job['name']}  →  {nexus.width_px} × {nexus.height_px}, {nexus.dtype}, {px:.3g} nm/px")

        emit("model", text="loading unet_final.pt (ResNet18 encoder, trained on 9 annotated images)")
        model = get_model(); p = model.p

        emit("resample")
        x, wpx, scale = _prepare(nexus.image, px, p)
        emit("resample", "ok", text=f"resample {px:.3g} → {wpx:.3g} nm/px  →  {x.shape[1]} × {x.shape[0]}")

        emit("context")
        air = air_mask(x, wpx, p)
        d_air, d_dark = context_features(x, wpx, p, air)
        chans = np.stack([(x - 0.5) / 0.25, (d_air - 0.5) / 0.25, (d_dark - 0.5) / 0.25]).astype(np.float32)
        emit("context", "ok", text="channels: image · distance to air · distance to dark bodies")

        # Tiled U-Net inference (same maths as UNetModel._predict_map, with progress events).
        model.net.eval()
        C, H, W = chans.shape
        t, s = p.patch, p.tile_stride
        Hp, Wp = max(H, t), max(W, t)
        Hp += (-(Hp - t)) % s; Wp += (-(Wp - t)) % s
        xp = np.pad(chans, ((0, 0), (0, Hp - H), (0, Wp - W)), mode="reflect")
        win = np.outer(np.hanning(t + 2)[1:-1], np.hanning(t + 2)[1:-1]).astype(np.float32) + 1e-3
        acc = np.zeros((Hp, Wp), np.float32); wsum = np.zeros_like(acc)
        coords = [(y, x0) for y in range(0, Hp - t + 1, s) for x0 in range(0, Wp - t + 1, s)]
        # tile rectangles in original-image fractions, so the page can draw them
        tiles = [[x0 / W, y / H, t / W, t / H] for y, x0 in coords]
        emit("unet", n=len(coords), tiles=tiles, text=f"{len(coords)} tiles of {t} × {t} px, stride {s}")
        with torch.no_grad():
            for i, (y, x0) in enumerate(coords):
                xb = torch.from_numpy(xp[None, :, y:y + t, x0:x0 + t].copy())
                q = torch.sigmoid(model.net(xb))[0, 0].numpy()
                acc[y:y + t, x0:x0 + t] += q * win; wsum[y:y + t, x0:x0 + t] += win
                emit("tile", i=i, n=len(coords))
        emit("unet", "ok")

        emit("stitch")
        prob = filters.gaussian((acc / wsum)[:H, :W], p.prob_smooth_nm / wpx)
        emit("stitch", "ok", text="stitched overlapping tiles into one probability map")

        emit("hyst")
        mask = postprocess(prob, wpx, p)
        if scale < 1.0:
            mask = transform.resize(mask.astype(np.float32), nexus.image.shape, order=0) > 0.5
            prob = transform.resize(prob, nexus.image.shape, order=1)
        job["mask"], job["prob"] = mask, prob
        pieces = int(measure.label(mask, connectivity=2).max())
        area = float(mask.sum() * px * nexus.pixel_height_nm / 1e6)
        conf = float(prob[mask].mean()) if mask.any() else 0.0
        job["seg"] = {"pieces": pieces, "area_um2": area, "confidence": conf}
        emit("hyst", "ok", text=f"hysteresis hi {p.hi:.2f} / lo {p.lo:.2f} · drop pieces shorter than {p.min_len_nm / 1000:g} µm")
        emit("done", "ok", pieces=pieces, area_um2=area, confidence=conf, found=bool(mask.any()))

    return _stream(work)


@app.get("/api/job/{job_id}/thickness")
def thickness(job_id: str):
    job = _job(job_id)

    def work(emit):
        from bmseg.centerlines import CenterlineParameters, prepare_centerlines
        from bmseg.masked_image_analysis import (SamplingParameters, TrackingParameters, analyze_image,
                                                 load_config, summarize_measurements)

        mask, nexus = job["mask"], job["nexus"]
        if mask is None or not mask.any():
            raise ValueError("No membrane found yet. Run the segmentation first.")
        config = load_config()
        sampling = SamplingParameters(**config["sampling"])
        tracking = TrackingParameters(**config["tracking"])
        sizes = {"pixel_width_nm": nexus.pixel_width_nm, "pixel_height_nm": nexus.pixel_height_nm}

        emit("cl")
        centerlines = prepare_centerlines(mask, **sizes, parameters=CenterlineParameters(**config["centerline_preprocessing"]),
                                          boundary_margin_nm=config["annotation_continuity"]["connection_distance_nm"])
        emit("cl", "ok", text=f"centre-line from the mask, smoothed over {config['centerline_preprocessing']['centerline_smoothing_scale_nm']:g} nm")

        emit("norm", text=f"intensity profiles across the membrane every {sampling.spacing_nm:g} nm (±{sampling.half_length_nm:g} nm)")
        annotation = SimpleNamespace(image=mask, x_nm=nexus.x_nm, y_nm=nexus.y_nm)
        emit("norm", "ok")
        emit("edge", text="tracking both membrane borders on the raw image")
        measurements = analyze_image(nexus, annotation, sampling, tracking, centerlines)
        emit("edge", "ok")

        emit("stat")
        summary = summarize_measurements(measurements)
        ok = [m for m in measurements if m.status == "ok" and isfinite(m.width_nm)]
        widths = np.array([m.width_nm for m in ok])
        H, W = mask.shape
        points = [[round(m.col_px / W, 5), round(m.row_px / H, 5), round(float(m.width_nm), 1)] for m in ok]
        rejected = {k: v for k, v in summary["counts"].items() if k != "ok"}
        result = {"n": len(ok), "rejected": rejected, "points": points}
        if len(widths):
            p10, p90 = np.percentile(widths, [10, 90])
            lo, hi = np.floor(widths.min() / 10) * 10, np.ceil(widths.max() / 10) * 10
            edges = np.arange(lo, hi + 8, 8)
            hist, _ = np.histogram(widths, bins=edges)
            result.update(median=round(float(np.median(widths)), 1), mean=round(float(widths.mean()), 1),
                          p10=round(float(p10), 1), p90=round(float(p90), 1), hist=hist.tolist(), edges=edges.tolist())
        result.update(job.get("seg", {}), px_nm=nexus.pixel_width_nm, outside_training=job["info"]["outside_training"])
        emit("stat", "ok", text=(f"median {result['median']} nm · P10–P90 {result['p10']}–{result['p90']} nm"
                                 if len(widths) else "no profile passed the quality checks"))
        why = " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(rejected.items())) or "none"
        emit("rep", "ok", text=f"{len(ok)} accepted profiles · rejected: {why}")
        emit("result", "ok", **result)

    return _stream(work)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")
