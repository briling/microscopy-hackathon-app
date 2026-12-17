# Lamina web app

A browser interface for the basement membrane pipeline. `server.py` (FastAPI)
runs the same `bmseg` code as the Streamlit app and streams one event per
pipeline step, so the architecture diagram lights up while each step runs.

## Run it

From the repository root:

```bash
uv venv
uv pip install -r requirements.txt
uv run uvicorn server:app --port 8000
```

Then open http://localhost:8000. Drop in a TEM `.nxs` file or use the example.

## How it works

| Request | What it does |
| --- | --- |
| `POST /api/upload` | Saves the `.nxs` file, reads image and pixel size, returns a job id |
| `POST /api/example` | Same, for `examples/Os80_IIb_46.nxs` |
| `GET /api/job/<id>/segment` | Event stream: load, resample, context channels, every U-Net tile, stitch, hysteresis, mask stats |
| `GET /api/job/<id>/thickness` | Event stream: centre-line, profiles, edge tracking, statistics, thickness points |
| `GET /api/job/<id>/image.jpg`, `mask.png` | Image and mask overlay for the viewer |

The segmentation repeats `UNetModel.predict` step by step (tile by tile) to report
progress; its mask is identical to `predict`'s. The thickness step calls
`prepare_centerlines` and `analyze_image` with `masked_image_analysis.json`, as
`thickness_report.py` does. Jobs are kept in memory and in the system temp folder,
which is fine for a demo but not for many users.
