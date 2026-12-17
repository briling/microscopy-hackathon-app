# Microscopy image preview

From this directory, run the app with uv:

```bash
uv run --no-project --with-requirements requirements.txt streamlit run streamlit_app.py
```

Upload one TEM NeXus (`.nxs`) file or select **use example** to open the bundled
`Os80_IIb_46.nxs`. The app shows the Event1 image and the pixel size in
nanometers alongside the field of view in micrometers. Open
**NeXus metadata** below the image for image dimensions and any available
instrument and processing details.

The app bundles `NexusImage` and its utility from `microscopy-hackathon` at
commit `8afc7ac` so it can run from a standalone repository.

To deploy on [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
place these files at the root of a GitHub repository and select
`streamlit_app.py` as the main file path.
