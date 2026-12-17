from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from PIL import Image

from bmseg.io.nexus import NexusImage


EXAMPLE_PATH = Path(__file__).parent / "examples" / "Os80_IIb_46.nxs"
CHECKPOINT_PATH = Path(__file__).parent / "models" / "unet_final.pt"


def metadata_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


@st.cache_resource
def load_final_model():
    import torch

    from bmseg.segment.unet import UNetModel

    model = UNetModel.load(CHECKPOINT_PATH)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return model


def clear_prediction() -> None:
    st.session_state.pop("membrane_overlay", None)
    st.session_state.pop("membrane_mask", None)
    st.session_state.pop("thickness_figures", None)


st.set_page_config(
    page_title="AI-Powered Basement Membrane Segmentation and Quantification",
    page_icon="🫁",
)
st.title("AI-Powered Basement Membrane Segmentation and Quantification")


upload_column, example_column = st.columns([3, 1], vertical_alignment="center")
if example_column.button("Example"):
    clear_prediction()
    st.session_state.using_example = True
    # A new uploader key clears any previously uploaded file.
    st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1


uploaded_file = upload_column.file_uploader(
    "Upload one NeXus file or use an example",
    type=["nxs"],
    accept_multiple_files=False,
    key=f"nexus_upload_{st.session_state.get('upload_revision', 0)}",
    on_change=clear_prediction,
)
if uploaded_file is not None:
    st.session_state.using_example = False

using_example = st.session_state.get("using_example", False)
if using_example or uploaded_file is not None:
    try:
        if using_example:
            nexus_image = NexusImage(EXAMPLE_PATH)
        else:
            with TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "upload.nxs"
                path.write_bytes(uploaded_file.getbuffer())
                nexus_image = NexusImage(path)
        preview = Image.fromarray(nexus_image.image)
    except (OSError, KeyError, TypeError, ValueError):
        if using_example:
            st.error("Could not read the bundled example NeXus file.")
        else:
            st.error("Could not read the image from this NeXus file. Upload a TEM .nxs file with an Event1 image.")
    else:
        if using_example:
            st.download_button(
                f"Example file: {EXAMPLE_PATH.name}",
                data=EXAMPLE_PATH.read_bytes(),
                file_name=EXAMPLE_PATH.name,
                type="tertiary",
                on_click="ignore",
            )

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

        prediction_area = st.container()
        if st.button("Find the basement membrane!"):
            clear_prediction()
            if width is None or not isfinite(width) or width <= 0:
                st.error("The U-Net requires a positive pixel width in nanometers.")
            else:
                try:
                    with st.spinner("Looking for the basement membrane…"):
                        mask, _ = load_final_model().predict(nexus_image.image, width)
                        original = preview.convert("RGB")
                        red = Image.new("RGB", original.size, (255, 0, 0))
                        st.session_state["membrane_overlay"] = Image.composite(
                            red, original, Image.fromarray(mask)
                        )
                        st.session_state["membrane_mask"] = mask
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    st.error(f"Could not run the final U-Net: {error}")

        thickness_area = prediction_area.container()
        if "membrane_mask" in st.session_state and prediction_area.button("Analyze the membrane thickness"):
            st.session_state.pop("thickness_figures", None)
            try:
                with thickness_area, st.spinner("Determining membrane thickness…"):
                    from bmseg.thickness_report import thickness_figures

                    filename = EXAMPLE_PATH.name if using_example else uploaded_file.name
                    st.session_state["thickness_figures"] = thickness_figures(
                        nexus_image, st.session_state["membrane_mask"], filename
                    )
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                thickness_area.error(f"Could not determine membrane thickness: {error}")

        if "membrane_overlay" in st.session_state:
            prediction_area.image(
                st.session_state["membrane_overlay"],
                caption="Prediction in red",
                output_format="PNG",
            )

        for caption, figure in st.session_state.get("thickness_figures", ())[:1]:
            thickness_area.image(figure, caption=caption, output_format="PNG")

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

st.link_button(
    "View project on GitHub",
    "https://github.com/GinzburgLev/microscopy-hackathon",
    icon=":material/code:",
)
