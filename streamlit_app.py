from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from PIL import Image

from bmseg.io.nexus import NexusImage


def metadata_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


st.set_page_config(page_title="Microscopy image preview")
st.title("Microscopy image preview")

uploaded_file = st.file_uploader(
    "Upload one NeXus file",
    type=["nxs"],
    accept_multiple_files=False,
)
if uploaded_file is not None:
    try:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "upload.nxs"
            path.write_bytes(uploaded_file.getbuffer())
            nexus_image = NexusImage(path)
        preview = Image.fromarray(nexus_image.image)
    except (OSError, KeyError, TypeError, ValueError):
        st.error("Could not read the image from this NeXus file. Upload a TEM .nxs file with an Event1 image.")
    else:
        width = nexus_image.pixel_width_nm
        height = nexus_image.pixel_height_nm
        field_width = nexus_image.field_width_um
        field_height = nexus_image.field_height_um

        if width is None or height is None:
            calibration = "Pixel size: Unavailable"
        else:
            calibration = f"Pixel size: {width:.4g}×{height:.4g} nm"
        if field_width is not None and field_height is not None:
            calibration += f"  |  Field of view: {field_width:.4g}×{field_height:.4g} µm"

        st.text(calibration)
        st.image(preview)

        with st.expander("NeXus metadata"):
            metadata = nexus_image.metadata
            if metadata["title"]:
                st.text(f"Title: {metadata['title']}")
            st.text(f"Image dimensions: {nexus_image.width_px}x{nexus_image.height_px} px")
            st.text(f"Data type: {nexus_image.dtype}")

            for group, heading in (("instrument", "Instrument"), ("process", "Processing")):
                if metadata[group]:
                    st.subheader(heading)
                    rows = [
                        {
                            "Field": name,
                            "Value": metadata_text(entry["value"]),
                            "Attributes": ", ".join(
                                f"{key}={metadata_text(value)}"
                                for key, value in entry["attributes"].items()
                            ),
                        }
                        for name, entry in metadata[group].items()
                    ]
                    st.dataframe(rows, hide_index=True)
