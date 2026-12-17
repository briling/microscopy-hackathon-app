"""Render the hackathon thickness reports for the current image and mask."""

from io import BytesIO
from math import isfinite
from threading import Lock
from types import SimpleNamespace

from bmseg.centerlines import CenterlineParameters, prepare_centerlines
from bmseg.masked_image_analysis import (
    SamplingParameters,
    TrackingParameters,
    analyze_image,
    load_config,
    measure_annotation_fragments,
    plot_batch_comparison,
    plot_image_report,
    plot_width_comparison,
    summarize_measurements,
)

_plot_lock = Lock()


def thickness_figures(source, mask, filename: str) -> list[tuple[str, bytes]]:
    pixel_sizes = {
        "pixel_width_nm": source.pixel_width_nm,
        "pixel_height_nm": source.pixel_height_nm,
    }
    if any(size is None or not isfinite(size) or size <= 0 for size in pixel_sizes.values()):
        raise ValueError("Thickness analysis requires positive pixel width and height in nanometers.")

    config = load_config()
    sampling = SamplingParameters(**config["sampling"])
    tracking = TrackingParameters(**config["tracking"])
    connection_distance = config["annotation_continuity"]["connection_distance_nm"]
    centerlines = prepare_centerlines(
        mask,
        **pixel_sizes,
        parameters=CenterlineParameters(**config["centerline_preprocessing"]),
        boundary_margin_nm=connection_distance,
    )
    annotation = SimpleNamespace(image=mask, x_nm=source.x_nm, y_nm=source.y_nm)
    measurements = analyze_image(source, annotation, sampling, tracking, centerlines)
    records = {
        filename: {
            "image_id": 1,
            "annotation_continuity": measure_annotation_fragments(
                mask,
                **pixel_sizes,
                connection_distance_nm=connection_distance,
                centerlines=centerlines,
            ),
            **summarize_measurements(measurements),
        }
    }

    with _plot_lock:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figures = []
        try:
            report = plot_image_report(source, annotation, measurements, sampling)
            figures.append(("Thickness report", report))
            report.suptitle(filename, parse_math=False)

            comparison = plot_batch_comparison(records)
            figures.append(("Profile and fragment summary", comparison))
            comparison.suptitle("Accepted widths and predicted membrane fragments")

            widths = plot_width_comparison(records)
            figures.append(("Accepted width statistics", widths))
            for figure in (comparison, widths):
                for axis in figure.axes:
                    axis.set_xticks([0], [filename], parse_math=False)
                    axis.set_xlabel("NeXus file")

            rendered = []
            for caption, figure in figures:
                with BytesIO() as data:
                    figure.savefig(data, format="png", dpi=180)
                    rendered.append((caption, data.getvalue()))
            return rendered
        finally:
            for _, figure in figures:
                plt.close(figure)
