# Lamina web app

A browser app that finds the basement membrane in a TEM NeXus (`.nxs`) image and
measures its thickness, while showing which part of the pipeline is running.

## Features

- Drag and drop a `.nxs` file, click to choose one, or use the bundled example.
- A live architecture diagram: each pipeline block and U-Net layer lights up
  while the server runs it, and the image shows the tile being processed.
- A live log with the real values of each step (pixel size, grid, tiles,
  thresholds, timings).
- Three views (image, membrane mask, local thickness), with wheel zoom up to 800%,
  pan, and the thickness value on hover.
- Results: median thickness, P10–P90 range, number of profiles, membrane pieces,
  a histogram and a short interpretation.
- A warning for images that are coarser than the training data.
- Light and dark themes, and it works on narrow screens.

## How it works

The app has two parts that talk over HTTP:

- **`web/index.html`**: the page. Plain HTML, CSS and JavaScript with no
  framework and no build step. It handles upload, the zoomable viewer (canvas),
  the architecture diagram (SVG), the live log and the results.
- **`server.py`**: the backend. Python with FastAPI, served by uvicorn. It loads
  the final U-Net once and calls the `bmseg` code.

Streamlit is not used here. The Streamlit app (`streamlit_app.py`) and this app
live side by side and share `bmseg/`.

## Run it

From the repository root, after installing `requirements.txt`:

```bash
uv run uvicorn server:app --port 8000
```

## What happens during a run

1. **Upload.** The page sends the file to `POST /api/upload`, or calls
   `POST /api/example`. The server reads the image and pixel size with
   `NexusImage`, saves a preview, and returns a job id.
2. **Segmentation.** The page opens `GET /api/job/<id>/segment`, a
   Server-Sent Events stream. The server runs the U-Net step by step and sends a
   short event after each step. Each event lights up the matching block of the
   diagram and adds a line to the log. The steps are:
   - load
   - resample to 8 nm
   - context channels
   - every U-Net tile
   - stitch
   - hysteresis clean-up
   - mask statistics

   The page then downloads `mask.png`.
3. **Thickness.** `GET /api/job/<id>/thickness` streams the next steps:
   - centre-line
   - profiles
   - edge tracking
   - statistics

   The last event carries every accepted measurement point (position and
   width), the median, P10, P90 and a histogram.

| Request | Returns |
| --- | --- |
| `POST /api/upload` (form field `file`) | job id, name, size, pixel size, field of view, coarse-image flag |
| `POST /api/example` | the same, for `examples/Os80_IIb_46.nxs` |
| `GET /api/job/<id>/segment` | event stream (see above) |
| `GET /api/job/<id>/thickness` | event stream (see above) |
| `GET /api/job/<id>/image.jpg` | preview of the image (contrast stretched, 0.5–99.5 percentile) |
| `GET /api/job/<id>/mask.png` | the mask as a transparent overlay |

**Same results as the Streamlit app.** The segmentation stream repeats
`UNetModel.predict` tile by tile so it can report progress. We checked that its
mask is identical to `predict`'s. The thickness stream calls
`prepare_centerlines` and `analyze_image` with `bmseg/masked_image_analysis.json`,
as `thickness_report.py` does. On `Os80_IIb_44` both give 409 accepted profiles
and a median of 111.1 nm.

## How the interpretation is produced

The interpretation is rule-based, not AI. The `interpretation()` function in
`index.html` compares the run's numbers with fixed thresholds and fills in
prepared sentences, so the same file always gets the same text.

| Check | Rule | Text |
| --- | --- | --- |
| Thickness level | median below 65 nm / 65–130 nm / above 130 nm | thinner than usual / typical / thicker than usual (with a caution to check the map) |
| Uniformity | P90 / P10 above 1.8 | not uniform, with possible causes (fused laminae, oblique cut); otherwise fairly uniform |
| Continuity | 4 or fewer membrane pieces | largely continuous; otherwise fragmented |
| Data quality | under 60% of profiles accepted | advise caution |
| Magnification | pixel size above 16 nm | coarser than the training images, check by eye |

The reference values (`REF` at the top of the script) come from the 46-image
Charité dataset: per-image medians of 65 to 130 nm, and a dataset median of
about 99 nm over 39 measured images. The cut-offs are our own judgement, not
clinical thresholds, and should be confirmed with the Charité team.

## Deploy

The app needs a host that runs a Python web server with about 2 GB of RAM for
PyTorch. Streamlit Community Cloud only runs Streamlit apps, so it cannot host
this one. Options:

- **Hugging Face Spaces (Docker type), the live deployment.** The app runs at
  [huggingface.co/spaces/kmoral/lamina](https://huggingface.co/spaces/kmoral/lamina).
  Docker Spaces need a Hugging Face PRO or Team account. `deploy/huggingface/`
  holds the `Dockerfile`, the Space card (`README.md`) and `deploy.sh`. To deploy
  or update the Space, run from the repository root:

  ```bash
  uvx --from huggingface_hub hf auth login        # once, with a write token
  bash deploy/huggingface/deploy.sh kmoral/lamina
  ```

  The script uploads only what the Space needs, and only what changed. It was
  tested in Docker with the Space's CPU tier (2 CPUs): the example segments in
  about 7 s and measures in about 9 s.
- **Render, Railway or Fly.io.** General app hosts with a similar setup. Free
  tiers are smaller and may sleep when idle.
- **A FAIRmat or HU server.** Run uvicorn behind the institute's web server,
  next to NOMAD.

## Limits

- Jobs are kept in memory and in the system temp folder (`lamina_jobs/`). That
  is fine for a demo, but use a proper job store and cleanup before many people
  use it.
- Coarse images are slow on small CPUs, because they need many more tiles.
  Image 32 (25.7 nm/px) takes about 2.5 min on 4 slow cores, while image 44
  takes about 30 s.
