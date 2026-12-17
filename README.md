# Microscopy image preview

From this directory, run the app with uv:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Upload one TEM NeXus (`.nxs`) file or select **use example** to open the bundled
`Os80_IIb_46.nxs`. The app shows the Event1 image and the pixel size in
nanometers alongside the field of view in micrometers. Open
**NeXus metadata** below the image for image dimensions and any available
instrument and processing details.

Select **Find the basement membrane!** to run the final U-Net on the current
image. The red overlay appears above the button at the original image resolution.
The app loads the saved final checkpoint from `models/unet_final.pt` and uses the
same preprocessing, tiled prediction, and post-processing as
`scripts/predict_from_checkpoints.py --sets final` in the hackathon repository.

After prediction, select **determine thinkness** to run the hackathon's
thickness analysis on the current mask. The thickness report, profile and
fragment summary, and accepted width statistics appear beneath the red overlay.

The app bundles `NexusImage` and its utility from `microscopy-hackathon` at
commit `8afc7ac`, plus the U-Net and thickness analysis from commit `250ee7c`,
so it can run from a standalone repository.

To deploy on [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
place these files at the root of a GitHub repository, select
`streamlit_app.py` as the main file path, and choose Python 3.13.
