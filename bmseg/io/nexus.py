from pathlib import Path

from PIL import Image
import h5py
import numpy as np
from bmseg.io.utils import numpy_to_png

NANOMETRES_PER_UNIT = {"nm": 1.0, "um": 1000.0, "µm": 1000.0, "μm": 1000.0}

def _read_axis_nm(dataset: h5py.Dataset) -> np.ndarray:
    units = dataset.attrs.get("units")
    if isinstance(units, bytes):
        units = units.decode("utf-8")
    if units not in NANOMETRES_PER_UNIT:
        raise ValueError(f"{dataset.name} has unsupported axis units {units!r}")
    return dataset[()] * NANOMETRES_PER_UNIT[units]


def _pixel_size_nm(axis_nm: np.ndarray) -> float | None:
    if axis_nm.size < 2:
        return None
    return float(np.abs(np.diff(axis_nm)).mean())


def _read_metadata(group: h5py.Group | None) -> dict:
    """Read metadata datasets by their paths relative to the group."""
    metadata = {}

    def read_dataset(name: str, item: h5py.Group | h5py.Dataset) -> None:
        if isinstance(item, h5py.Dataset):
            value = item.asstr()[()] if h5py.check_string_dtype(item.dtype) else item[()]
            metadata[name] = {"value": value, "attributes": dict(item.attrs)}

    if group is not None:
        group.visititems(read_dataset)
    return metadata


class NexusImage:
    """Load a NeXus image and its metadata. Event2 is a boolean mask."""


    def __init__(self, path: str | Path, event=1) -> None:

        MEASUREMENT = "entry1/measurement"
        EVENT_IMAGE = f"{MEASUREMENT}/event{event}/image1"
        EVENT_IMAGE_GROUP = f"{EVENT_IMAGE}/image_2d"
        EVENT_IMAGE_DATASET = f"{EVENT_IMAGE_GROUP}/real"

        self.path = Path(path)
        with h5py.File(self.path, "r") as nexus_file:
            group = nexus_file[EVENT_IMAGE_GROUP]
            self.image = nexus_file[EVENT_IMAGE_DATASET][()]
            if event == 2:
                self.image = self.image.astype(bool, copy=False)
            self.x_nm = _read_axis_nm(group["axis_i"])
            self.y_nm = _read_axis_nm(group["axis_j"])
            title = group.get("title")
            self.metadata = {
                "title": None if title is None else title.asstr()[()],
                "process": _read_metadata(nexus_file.get(f"{EVENT_IMAGE}/process")),
                "instrument": _read_metadata(nexus_file.get(f"{MEASUREMENT}/instrument")),
            }

        self.height_px, self.width_px = self.image.shape
        self.dtype = self.image.dtype
        self.pixel_width_nm = _pixel_size_nm(self.x_nm)
        self.pixel_height_nm = _pixel_size_nm(self.y_nm)
        self.field_width_um = (
            None if self.pixel_width_nm is None else self.width_px * self.pixel_width_nm / 1000
        )
        self.field_height_um = (
            None if self.pixel_height_nm is None else self.height_px * self.pixel_height_nm / 1000
        )

    def save_png(self, path: str | Path) -> None:
        numpy_to_png(self.image, path)


class NexusImageDataset:
    """Load the original TEM Event1 images from a data folder."""

    def __init__(self, data_dir: str | Path = "data/TEM_nxs_files") -> None:
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"TEM NeXus folder not found: {self.data_dir}")

        paths = sorted(path for path in self.data_dir.glob("Os80_IIb_??.nxs") if path.is_file())
        self.images = {int(path.stem.split("_")[2]): NexusImage(path, event=1) for path in paths}

        paths2 = sorted(path for path in self.data_dir.glob("Os80_IIb_??_*mina.nxs") if path.is_file())
        self.annotations = {int(path.stem.split("_")[2]): NexusImage(path, event=2) for path in paths2}
