# Lamina: basement membrane segmentation and thickness

Lamina finds the alveolar basement membrane in transmission electron microscopy
(TEM) images of lung tissue and measures its thickness. You upload a NeXus
(`.nxs`) image, and a U-Net traces the membrane. The app then measures the local
thickness every 40 nm along it and reports the statistics with a short
interpretation. While the pipeline runs, a live diagram lights up each step.

Built at the [ML for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(challenge 1.11, *AI-Powered Basement Membrane Segmentation and Quantification*).
The full project, with training, cross-validation and analysis, is at
[GinzburgLev/microscopy-hackathon](https://github.com/GinzburgLev/microscopy-hackathon).

**Try it online:** [huggingface.co/spaces/kmoral/lamina](https://huggingface.co/spaces/kmoral/lamina).
The Space sleeps when idle, so the first visit can take about a minute.

## Quick start

To run it on your own computer:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
uv run uvicorn server:app --port 8000
```

Then open http://localhost:8000:

1. Drop a TEM `.nxs` file on the page, or use the bundled example
   `examples/Os80_IIb_46.nxs`.
2. Select **Find the basement membrane**. The server runs the U-Net tile by
   tile. The image shows which tile is being processed, and the diagram shows
   which step is running.
3. Select **Measure thickness**. The local thickness is drawn along the
   membrane, followed by the median, the P10–P90 range, a histogram and an
   interpretation.

Zoom with the mouse wheel, the +/− buttons or a double-click, and drag to pan.
Hover over the thickness map to read single values.

## What it does

| Step | What happens |
| --- | --- |
| Read | The image and pixel size are read from the NeXus file (`bmseg/io/nexus.py`) |
| Prepare | The image is resampled to 8 nm/px, with two context channels added: distance to air and distance to dark bodies |
| Segment | A U-Net (ResNet18 encoder, 14.3 M parameters, trained on 9 annotated images) predicts the membrane on overlapping 256 × 256 tiles |
| Clean up | Hysteresis thresholding keeps confident, long, band-shaped pieces (at least 1 µm) |
| Measure | Intensity profiles are taken across the membrane every 40 nm, and both borders are tracked on the raw image (`bmseg/masked_image_analysis.py`) |
| Report | Median, P10–P90, histogram, number of pieces and a rule-based interpretation |

In three-fold cross-validation on the 9 annotated images, the U-Net reached a
centre-line F1 of 0.66 at 60 nm tolerance, against 0.27 for a classical baseline.
Across the 39 measurable images of the dataset, the typical thickness is about
100 nm.

**Limits.** The model was trained on images at 3.4 to 15.6 nm/px. Coarser images
get a warning in the app, because the membrane is often fragmented at those
magnifications. The interpretation compares results with this dataset using fixed
thresholds. It is a measurement aid, not a diagnosis.

## Repository layout

| Path | Contents |
| --- | --- |
| `server.py` | FastAPI backend: upload, segmentation and thickness, streamed step by step as Server-Sent Events |
| `web/index.html` | The interface (HTML, CSS and JavaScript, no build step) |
| `web/README.md` | How the app works: requests, events, interpretation rules |
| `bmseg/` | The science code: NeXus loader, U-Net, post-processing, centre-lines, thickness analysis |
| `models/unet_final.pt` | Final U-Net trained on all 9 annotated images |
| `examples/Os80_IIb_46.nxs` | Example TEM image |
| `deploy/huggingface/` | Dockerfile, Space card and upload script for the Hugging Face Space |
| `streamlit_app.py` | The earlier Streamlit interface (see below) |

`bmseg/` bundles code from `microscopy-hackathon`: `NexusImage` and its utility
at commit `8afc7ac`, and the U-Net and thickness analysis at commit `250ee7c`.
That way the app runs from this repository alone.

## Streamlit version

The first version of the app is still available. It uses the same model and
thickness analysis, and shows the thickness report figures and the NeXus
metadata:

```bash
.venv/bin/python -m streamlit run streamlit_app.py
```

It can be deployed on
[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
with `streamlit_app.py` as the main file and Python 3.13. The Lamina app needs a
host that runs a Python web server instead. It is deployed as a Hugging Face
Docker Space (see `web/README.md`).

## Team and data

Ksenia Briling, Keila Moral and Lev Ginzburg (FAIRmat, HU Berlin).

TEM data: S. Timm and M. Ochs (Charité) and C. Koch (HU Berlin), published on
[NOMAD](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ).
